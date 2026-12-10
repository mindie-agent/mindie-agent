# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit-bearing work, semantic effects and iteration records.

[Role]
  Define immutable shape lineage, work records, semantic/state/field effects
  and the common program-fragment contract used by workload lowering and
  downstream model/framework/native adapters.

[Invariants]
  * Every op keeps semantic, local, padded and launch shapes distinct.
  * GEMM work is 2*M*N*K; vector work is elements*ops_per_element.
  * No output token is added by a work constructor.
  * Every WorkItem carries a unit; useful work is never charged as issued
    service.  Ports, semantic references, state effects and allocations are
    explicit immutable records, not inferred defaults.

[Timeouts & Locks]
  Pure arithmetic.  No I/O or locks.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, TypeAlias, TypedDict, TypeVar, overload

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, canonical_json_value
from mindie_agent.sim.ir.cache_abi import KvPointwiseKind
from mindie_agent.sim.ir.cache_abi import StateEffect as StateEffect
from mindie_agent.sim.ir.domain_types import (
    DTypeFlops,
    NodeId,
    OpFamilyId,
    PortName,
    PortPrecisionReq,
    ResourceKey,
    dtype_flop_entries,
)
from mindie_agent.sim.ir.leaf_linkage import SpeculativeRole
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    EMPTY_WEIGHT_QUANT_CONTRACT,
    CaptureSplitSource,
    ControlEdgeKind,
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
    WeightQuantContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    EMPTY_FRAGMENT_SEMANTICS,
    FragmentSemantics,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
)
from mindie_agent.sim.ir.op_semantics import OpAlgebraicSemantics
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot

from .common import ModelingError
from .datapath import SourceRef
from .invocation import Occurrence
from .json_wire import (
    WireEncoder,
    encode_json,
    is_wire_null,
    project_json,
    slot_wire_value,
    wire_array,
    wire_integer,
    wire_mapping,
    wire_number,
)
from .subgraphs import PortSet
from .workload import IterationPlan

_EMPTY_PORT_SET = PortSet()

#: What a semantic reference points at.  References explain structure and
#: matching; they never decide whether an occurrence executes.
SEMANTIC_REF_KINDS = frozenset({
    "model", "subgraph", "operator", "layer", "request", "batch",
    "implementation", "runtime",
})

#: State actions keep produce/consume/commit/rollback distinct.
STATE_EFFECT_ACTIONS = frozenset({"read", "write", "commit", "rollback"})

#: Every transformation states what happens to a field it consumes.
FIELD_ACTIONS = frozenset({"preserve", "rewrite", "consume"})

#: Useful work is what the user asked for; issued work is what the selected
#: implementation really executes.  Only issued work consumes resource service.
WORK_KINDS = frozenset({"useful", "issued"})

LinearMethod = Literal["dense", "w8a8", "w4a8", "w4a16", "w8a16", "w4a4_laos", "fp8", "mx_fp8", "mx_fp4", "none"]
LINEAR_METHODS: frozenset[LinearMethod] = frozenset({"dense", "w8a8", "w4a8", "w4a16", "w8a16", "w4a4_laos", "fp8", "mx_fp8", "mx_fp4", "none"})

ActivationQuantMode = Literal["none", "static_per_tensor", "dynamic_per_token", "dynamic_mx32", "pd_mixed"]

KernelReadiness = Literal["shipping", "proposed_pr", "synthesized_target", "tiler_extension"]
KERNEL_READINESS_VALUES: frozenset[KernelReadiness] = frozenset({
    "shipping", "proposed_pr", "synthesized_target", "tiler_extension",
})

KernelBackend = Literal[
    "CANN", "HCCL/MC2", "Triton", "TileLang", "AscendC", "Catlass",
    "PyTorch-NPU", "Custom-Ops", "Host", "Logical",
]
KERNEL_BACKENDS: frozenset[KernelBackend] = frozenset({
    "CANN", "HCCL/MC2", "Triton", "TileLang", "AscendC", "Catlass",
    "PyTorch-NPU", "Custom-Ops", "Host", "Logical",
})

SerialPhasePipe = Literal[
    "cube", "vec_alu", "vec_sfu", "vec_reduce", "cast",
    "mte1", "mte2", "mte3", "fixpipe", "ub_copy", "link",
]
SERIAL_PHASE_PIPES: frozenset[SerialPhasePipe] = frozenset({
    "cube", "vec_alu", "vec_sfu", "vec_reduce", "cast",
    "mte1", "mte2", "mte3", "fixpipe", "ub_copy", "link",
})

SerialPhaseUnit = Literal["flop", "op", "bytes", "groups"]
SERIAL_PHASE_UNITS: frozenset[SerialPhaseUnit] = frozenset({"flop", "op", "bytes", "groups"})

L2AdmissionMode = Literal["stream", "reuse", "bypass"]
L2_ADMISSION_MODES: frozenset[L2AdmissionMode] = frozenset({"stream", "reuse", "bypass"})

OwnerKind = Literal["aic", "aiv", "mix", "hccl", "host"]
OWNER_KINDS: frozenset[OwnerKind] = frozenset({"aic", "aiv", "mix", "hccl", "host"})

_EMPTY_WEIGHT_BLOCK: tuple[()] = ()
_NO_PHASE_OVERLAPS: tuple[()] = ()
_QUANT_MODES: tuple[ActivationQuantMode, ...] = (
    "none", "static_per_tensor", "dynamic_per_token", "dynamic_mx32", "pd_mixed",
)
_KV_POINTWISE_KINDS: tuple[KvPointwiseKind, ...] = (
    "mul_inverse_scale", "add_offset", "round", "clamp", "cast_int8",
)
_SPECULATIVE_ROLES: tuple[SpeculativeRole, ...] = (
    "none", "target_verify", "cache_commit", "draft_step", "rejection_sample",
)


def _nonneg_int(value: int, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _nonneg_finite(value: float, code: str) -> float:
    if isinstance(value, bool):
        raise ModelingError(f"{code}:{value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ModelingError(f"{code}:{value!r}") from exc
    if not math.isfinite(num) or num < 0.0:
        raise ModelingError(f"{code}:{value!r}")
    return num


@dataclass(frozen=True, slots=True)
class _TensorPrecisionABIFields:
    linear_method: LinearMethod
    input_dtype: str
    weight_dtype: str = ""
    output_dtype: str = ""
    compute_dtype: str = ""
    accum_dtype: str = "fp32"
    weight_layout: str = "ND"
    weight_block: tuple[int, ...] = _EMPTY_WEIGHT_BLOCK
    weight_scale_dtype: str = ""
    weight_scale_bytes: int = 0
    act_group_size: int = 0
    act_scale_dtype: str = ""
    act_scale_pack: str = ""
    explicit_cast_on_entry: str = ""
    explicit_cast_on_exit: str = ""
    activation_quant_mode: ActivationQuantMode = "none"
    weight_offset_dtype: str = ""
    weight_quant: WeightQuantContract = EMPTY_WEIGHT_QUANT_CONTRACT


@dataclass(frozen=True, slots=True, init=False)
class TensorPrecisionABI(_TensorPrecisionABIFields):
    """Exact per-port execution precision, scaling, and layout ABI."""

    def __init__(
        self,
        linear_method: LinearMethod,
        input_dtype: str,
        weight_dtype: str = "",
        output_dtype: str = "",
        compute_dtype: str = "",
        accum_dtype: str = "fp32",
        weight_layout: str = "ND",
        weight_block: tuple[int, ...] = _EMPTY_WEIGHT_BLOCK,
        weight_scale_dtype: str = "",
        weight_scale_bytes: int = 0,
        act_group_size: int = 0,
        act_scale_dtype: str = "",
        act_scale_pack: str = "",
        explicit_cast_on_entry: str = "",
        explicit_cast_on_exit: str = "",
        activation_quant_mode: ActivationQuantMode = "none",
        weight_offset_dtype: str = "",
        weight_quant: WeightQuantContract = EMPTY_WEIGHT_QUANT_CONTRACT,
    ) -> None:
        if activation_quant_mode not in _QUANT_MODES:
            raise ModelingError(f"tensor_precision_abi_quant_mode_invalid:{activation_quant_mode}")
        if linear_method not in LINEAR_METHODS:
            raise ModelingError(f"tensor_precision_abi_method_invalid:{linear_method!r}")
        if not isinstance(input_dtype, str) or not input_dtype.strip():
            raise ModelingError("tensor_precision_abi_input_dtype_required")
        for attr, value in (
            ("weight_dtype", weight_dtype),
            ("output_dtype", output_dtype),
            ("compute_dtype", compute_dtype),
            ("accum_dtype", accum_dtype),
            ("weight_layout", weight_layout),
            ("weight_scale_dtype", weight_scale_dtype),
            ("act_scale_dtype", act_scale_dtype),
            ("act_scale_pack", act_scale_pack),
            ("explicit_cast_on_entry", explicit_cast_on_entry),
            ("explicit_cast_on_exit", explicit_cast_on_exit),
            ("weight_offset_dtype", weight_offset_dtype),
        ):
            if not isinstance(value, str):
                raise ModelingError(f"tensor_precision_abi_field_invalid:{attr}")
        block = tuple(weight_block)
        if any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 1 for dim in block):
            raise ModelingError(f"tensor_precision_abi_weight_block_invalid:{block!r}")
        input_dtype = input_dtype.strip().lower()
        weight_block = block
        weight_scale_bytes = _nonneg_int(weight_scale_bytes, "tensor_precision_abi_scale_bytes_invalid")
        act_group_size = _nonneg_int(act_group_size, "tensor_precision_abi_act_group_invalid")
        _TensorPrecisionABIFields.__init__(
            self,
            linear_method=linear_method, input_dtype=input_dtype, weight_dtype=weight_dtype,
            output_dtype=output_dtype, compute_dtype=compute_dtype, accum_dtype=accum_dtype,
            weight_layout=weight_layout, weight_block=weight_block,
            weight_scale_dtype=weight_scale_dtype, weight_scale_bytes=weight_scale_bytes,
            act_group_size=act_group_size,
            act_scale_dtype=act_scale_dtype, act_scale_pack=act_scale_pack,
            explicit_cast_on_entry=explicit_cast_on_entry, explicit_cast_on_exit=explicit_cast_on_exit,
            activation_quant_mode=activation_quant_mode, weight_offset_dtype=weight_offset_dtype,
            weight_quant=weight_quant,
        )

    @property
    def abi_signature(self) -> str:
        """Deterministic SHA-256 signature governing fusion and rewrite legality."""
        payload = encode_json(self.to_dict(), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def is_fusion_compatible(self, other: TensorPrecisionABI) -> bool:
        """Return True iff two ports can merge without an undeclared precision cast."""
        return isinstance(other, TensorPrecisionABI) and self.abi_signature == other.abi_signature

    def to_dict(self) -> JsonObject:
        return {
            "linear_method": self.linear_method,
            "input_dtype": self.input_dtype,
            "weight_dtype": self.weight_dtype,
            "output_dtype": self.output_dtype,
            "compute_dtype": self.compute_dtype,
            "accum_dtype": self.accum_dtype,
            "weight_layout": self.weight_layout,
            "weight_block": list(self.weight_block),
            "weight_scale_dtype": self.weight_scale_dtype,
            "weight_scale_bytes": self.weight_scale_bytes,
            **({"weight_quant": project_json(self.weight_quant)} if self.weight_quant != EMPTY_WEIGHT_QUANT_CONTRACT else {}),
            "activation_quant_mode": self.activation_quant_mode,
            "weight_offset_dtype": self.weight_offset_dtype,
            "act_group_size": self.act_group_size,
            "act_scale_dtype": self.act_scale_dtype,
            "act_scale_pack": self.act_scale_pack,
            "explicit_cast_on_entry": self.explicit_cast_on_entry,
            "explicit_cast_on_exit": self.explicit_cast_on_exit,
        }

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "linear_method": encode(self.linear_method),
            "input_dtype": encode(self.input_dtype),
            "weight_dtype": encode(self.weight_dtype),
            "output_dtype": encode(self.output_dtype),
            "compute_dtype": encode(self.compute_dtype),
            "accum_dtype": encode(self.accum_dtype),
            "weight_layout": encode(self.weight_layout),
            "weight_block": encode(self.weight_block),
            "weight_scale_dtype": encode(self.weight_scale_dtype),
            "weight_scale_bytes": encode(self.weight_scale_bytes),
            **({"weight_quant": encode(self.weight_quant)} if self.weight_quant != EMPTY_WEIGHT_QUANT_CONTRACT else {}),
            "act_group_size": encode(self.act_group_size),
            "act_scale_dtype": encode(self.act_scale_dtype),
            "act_scale_pack": encode(self.act_scale_pack),
            "explicit_cast_on_entry": encode(self.explicit_cast_on_entry),
            "explicit_cast_on_exit": encode(self.explicit_cast_on_exit),
            "activation_quant_mode": encode(self.activation_quant_mode),
            "weight_offset_dtype": encode(self.weight_offset_dtype),
        }


_RETIRED_LEGACY_DSL_TOKEN = "cann" + "bot"


@dataclass(frozen=True, slots=True)
class _KernelBindingFields:
    kernel_id: str
    backend: KernelBackend
    arch_family: str
    submodule: str = ""
    macro_module: str = ""
    readiness: KernelReadiness = field(kw_only=True)
    source_ref: Slot[SourceRef] = EMPTY_SLOT
    recipe_id: str = ""
    template_id: str = ""


@dataclass(frozen=True, slots=True, init=False)
class KernelBinding(_KernelBindingFields):
    """Architecture-verified kernel identity bound at executable operator birth."""

    def __init__(
        self,
        kernel_id: str,
        backend: KernelBackend,
        arch_family: str,
        submodule: str = "",
        macro_module: str = "",
        *,
        readiness: KernelReadiness,
        source_ref: Slot[SourceRef] = EMPTY_SLOT,
        recipe_id: str = "",
        template_id: str = "",
    ) -> None:
        if not isinstance(backend, str):
            raise ModelingError("kernel_binding_backend_invalid")
        if _RETIRED_LEGACY_DSL_TOKEN in backend.lower():
            raise ModelingError(f"kernel_binding_banned_backend:{backend!r}")
        if backend not in KERNEL_BACKENDS:
            raise ModelingError(f"kernel_binding_backend_unknown:{backend!r}")
        if not isinstance(kernel_id, str):
            raise ModelingError("kernel_binding_kernel_id_invalid")
        if _RETIRED_LEGACY_DSL_TOKEN in kernel_id.lower():
            raise ModelingError(f"kernel_binding_banned_kernel_id:{kernel_id!r}")
        if backend != "Logical" and not kernel_id.strip():
            raise ModelingError("kernel_binding_kernel_id_required")
        if not isinstance(arch_family, str) or not arch_family.strip():
            raise ModelingError("kernel_binding_arch_family_required")
        if readiness not in KERNEL_READINESS_VALUES:
            raise ModelingError(f"kernel_binding_readiness_invalid:{readiness!r}")
        if source_ref.present and not isinstance(source_ref.value, SourceRef):
            raise ModelingError("kernel_binding_source_ref_invalid")
        for attr, value in (
            ("submodule", submodule),
            ("macro_module", macro_module),
            ("recipe_id", recipe_id),
            ("template_id", template_id),
        ):
            if not isinstance(value, str):
                raise ModelingError(f"kernel_binding_field_invalid:{attr}")
        kernel_id = kernel_id.strip()
        arch_family = arch_family.strip()
        _KernelBindingFields.__init__(
            self,
            kernel_id=kernel_id, backend=backend, arch_family=arch_family, submodule=submodule,
            macro_module=macro_module, readiness=readiness, source_ref=source_ref, recipe_id=recipe_id,
            template_id=template_id,
        )

    def to_dict(self) -> JsonObject:
        return {
            "kernel_id": self.kernel_id,
            "backend": self.backend,
            "arch_family": self.arch_family,
            "submodule": self.submodule,
            "macro_module": self.macro_module,
            "readiness": self.readiness,
            "source_ref": project_json(self.source_ref.value.to_dict()) if self.source_ref.present else JsonNull.NULL,
            "recipe_id": self.recipe_id,
            "template_id": self.template_id,
        }

    def wire_fields(self, _encode: WireEncoder) -> JsonObject:
        return self.to_dict()


@dataclass(frozen=True, slots=True)
class _SerialPhaseSpecFields:
    name: str
    pipe: SerialPhasePipe
    owner_work: float
    unit: SerialPhaseUnit
    dependent_chain_steps: int = 0
    overlap_with: tuple[str, ...] = _NO_PHASE_OVERLAPS


@dataclass(frozen=True, slots=True, init=False)
class SerialPhaseSpec(_SerialPhaseSpecFields):
    """One causally ordered execution phase inside the busiest hardware owner."""

    def __init__(
        self,
        name: str,
        pipe: SerialPhasePipe,
        owner_work: float,
        unit: SerialPhaseUnit,
        dependent_chain_steps: int = 0,
        overlap_with: tuple[str, ...] = _NO_PHASE_OVERLAPS,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ModelingError("serial_phase_name_required")
        if pipe not in SERIAL_PHASE_PIPES:
            raise ModelingError(f"serial_phase_pipe_invalid:{pipe!r}")
        if unit not in SERIAL_PHASE_UNITS:
            raise ModelingError(f"serial_phase_unit_invalid:{unit!r}")
        name = name.strip()
        owner_work = _nonneg_finite(owner_work, "serial_phase_work_invalid")
        dependent_chain_steps = _nonneg_int(dependent_chain_steps, "serial_phase_chain_steps_invalid")
        overlaps = tuple(overlap_with)
        if not all(isinstance(item, str) and item.strip() for item in overlaps):
            raise ModelingError("serial_phase_overlap_with_invalid")
        overlap_with = overlaps
        _SerialPhaseSpecFields.__init__(
            self,
            name=name, pipe=pipe, owner_work=owner_work, unit=unit,
            dependent_chain_steps=dependent_chain_steps, overlap_with=overlap_with,
        )

    def to_dict(self) -> JsonObject:
        return {
            "name": self.name,
            "pipe": self.pipe,
            "owner_work": self.owner_work,
            "unit": self.unit,
            "dependent_chain_steps": self.dependent_chain_steps,
            "overlap_with": list(self.overlap_with),
        }

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "name": encode(self.name),
            "pipe": encode(self.pipe),
            "owner_work": encode(self.owner_work),
            "unit": encode(self.unit),
            "dependent_chain_steps": encode(self.dependent_chain_steps),
            "overlap_with": encode(self.overlap_with),
        }


@dataclass(frozen=True, slots=True)
class _OwnerMemoryResidencyFields:
    ub_live_bytes: int
    ub_capacity_bytes: int
    spill_reload_passes: int = 1
    owner_mte2_bytes: float = 0.0
    owner_mte3_bytes: float = 0.0
    shared_hbm_read_bytes: float = 0.0
    shared_hbm_write_bytes: float = 0.0
    l2_admission_mode: L2AdmissionMode = "reuse"


@dataclass(frozen=True, slots=True, init=False)
class OwnerMemoryResidency(_OwnerMemoryResidencyFields):
    """Distinguishes on-chip UB residency, owner-local DMA traffic, and shared HBM traffic."""

    def __init__(
        self,
        ub_live_bytes: int,
        ub_capacity_bytes: int,
        spill_reload_passes: int = 1,
        owner_mte2_bytes: float = 0.0,
        owner_mte3_bytes: float = 0.0,
        shared_hbm_read_bytes: float = 0.0,
        shared_hbm_write_bytes: float = 0.0,
        l2_admission_mode: L2AdmissionMode = "reuse",
    ) -> None:
        ub_live = _nonneg_int(ub_live_bytes, "owner_residency_ub_live_invalid")
        ub_cap = _nonneg_int(ub_capacity_bytes, "owner_residency_ub_capacity_invalid")
        if ub_cap > 0 and ub_live > ub_cap:
            raise ModelingError(
                f"owner_residency_ub_overflow:ub_live_bytes={ub_live}>ub_capacity_bytes={ub_cap}"
            )
        if l2_admission_mode not in L2_ADMISSION_MODES:
            raise ModelingError(f"owner_residency_l2_mode_invalid:{l2_admission_mode!r}")
        ub_live_bytes = ub_live
        ub_capacity_bytes = ub_cap
        spill_reload_passes = _nonneg_int(spill_reload_passes, "owner_residency_spill_passes_invalid")
        owner_mte2_bytes = _nonneg_finite(
            owner_mte2_bytes, "owner_residency_owner_mte2_bytes_invalid",
        )
        owner_mte3_bytes = _nonneg_finite(
            owner_mte3_bytes, "owner_residency_owner_mte3_bytes_invalid",
        )
        shared_hbm_read_bytes = _nonneg_finite(
            shared_hbm_read_bytes, "owner_residency_shared_hbm_read_bytes_invalid",
        )
        shared_hbm_write_bytes = _nonneg_finite(
            shared_hbm_write_bytes, "owner_residency_shared_hbm_write_bytes_invalid",
        )
        _OwnerMemoryResidencyFields.__init__(
            self,
            ub_live_bytes=ub_live_bytes, ub_capacity_bytes=ub_capacity_bytes,
            spill_reload_passes=spill_reload_passes, owner_mte2_bytes=owner_mte2_bytes,
            owner_mte3_bytes=owner_mte3_bytes, shared_hbm_read_bytes=shared_hbm_read_bytes,
            shared_hbm_write_bytes=shared_hbm_write_bytes, l2_admission_mode=l2_admission_mode,
        )

    def to_dict(self) -> JsonObject:
        return {
            "ub_live_bytes": self.ub_live_bytes,
            "ub_capacity_bytes": self.ub_capacity_bytes,
            "spill_reload_passes": self.spill_reload_passes,
            "owner_mte2_bytes": self.owner_mte2_bytes,
            "owner_mte3_bytes": self.owner_mte3_bytes,
            "shared_hbm_read_bytes": self.shared_hbm_read_bytes,
            "shared_hbm_write_bytes": self.shared_hbm_write_bytes,
            "l2_admission_mode": self.l2_admission_mode,
        }

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "ub_live_bytes": encode(self.ub_live_bytes),
            "ub_capacity_bytes": encode(self.ub_capacity_bytes),
            "spill_reload_passes": encode(self.spill_reload_passes),
            "owner_mte2_bytes": encode(self.owner_mte2_bytes),
            "owner_mte3_bytes": encode(self.owner_mte3_bytes),
            "shared_hbm_read_bytes": encode(self.shared_hbm_read_bytes),
            "shared_hbm_write_bytes": encode(self.shared_hbm_write_bytes),
            "l2_admission_mode": encode(self.l2_admission_mode),
        }


@dataclass(frozen=True, slots=True)
class _OwnerScheduleSpecFields:
    owner_kind: OwnerKind
    tiling_strategy: str
    parallel_axis: str
    work_tiles: int
    launched_owners: int
    active_owners: int
    total_owners: int
    max_tiles_per_owner: int
    residency: OwnerMemoryResidency
    serial_phases: tuple[SerialPhaseSpec, ...] = ()
    dispatch_envelope_source: str = ""


@dataclass(frozen=True, slots=True, init=False)
class OwnerScheduleSpec(_OwnerScheduleSpecFields):
    """Tiler-emitted physical owner schedule preserved through Engine and Rewrite."""

    def __init__(
        self,
        owner_kind: OwnerKind,
        tiling_strategy: str,
        parallel_axis: str,
        work_tiles: int,
        launched_owners: int,
        active_owners: int,
        total_owners: int,
        max_tiles_per_owner: int,
        residency: OwnerMemoryResidency,
        serial_phases: tuple[SerialPhaseSpec, ...] = (),
        dispatch_envelope_source: str = "",
    ) -> None:
        if owner_kind not in OWNER_KINDS:
            raise ModelingError(f"owner_schedule_kind_invalid:{owner_kind!r}")
        if not isinstance(tiling_strategy, str) or not tiling_strategy.strip():
            raise ModelingError("owner_schedule_tiling_strategy_required")
        if not isinstance(parallel_axis, str) or not parallel_axis.strip():
            raise ModelingError("owner_schedule_parallel_axis_required")
        work_tiles = _nonneg_int(work_tiles, "owner_schedule_work_tiles_invalid")
        launched = _nonneg_int(launched_owners, "owner_schedule_launched_owners_invalid")
        active = _nonneg_int(active_owners, "owner_schedule_active_owners_invalid")
        total = _nonneg_int(total_owners, "owner_schedule_total_owners_invalid")
        max_tiles = _nonneg_int(max_tiles_per_owner, "owner_schedule_max_tiles_invalid")
        if active > launched:
            raise ModelingError(f"owner_schedule_active_exceeds_launched:{active}>{launched}")
        if total > 0 and launched > total:
            raise ModelingError(f"owner_schedule_launched_exceeds_total:{launched}>{total}")
        if work_tiles > 0 and active < 1:
            raise ModelingError(f"owner_schedule_zero_active_for_positive_tiles:{work_tiles}")
        if work_tiles > 0:
            min_max_tiles = (work_tiles + active - 1) // active
            if max_tiles < min_max_tiles:
                raise ModelingError(
                    f"owner_schedule_max_tiles_understated:{max_tiles}<{min_max_tiles}"
                )
        if not isinstance(residency, OwnerMemoryResidency):
            raise ModelingError("owner_schedule_residency_invalid")
        phases = tuple(serial_phases)
        if not all(isinstance(phase, SerialPhaseSpec) for phase in phases):
            raise ModelingError("owner_schedule_serial_phases_invalid")
        if not isinstance(dispatch_envelope_source, str):
            raise ModelingError("owner_schedule_dispatch_source_invalid")
        tiling_strategy = tiling_strategy.strip()
        parallel_axis = parallel_axis.strip()
        launched_owners = launched
        active_owners = active
        total_owners = total
        max_tiles_per_owner = max_tiles
        serial_phases = phases
        _OwnerScheduleSpecFields.__init__(
            self,
            owner_kind=owner_kind, tiling_strategy=tiling_strategy, parallel_axis=parallel_axis,
            work_tiles=work_tiles, launched_owners=launched_owners, active_owners=active_owners,
            total_owners=total_owners, max_tiles_per_owner=max_tiles_per_owner, residency=residency,
            serial_phases=serial_phases, dispatch_envelope_source=dispatch_envelope_source,
        )

    def to_dict(self) -> JsonObject:
        return {
            "owner_kind": self.owner_kind,
            "tiling_strategy": self.tiling_strategy,
            "parallel_axis": self.parallel_axis,
            "work_tiles": self.work_tiles,
            "launched_owners": self.launched_owners,
            "active_owners": self.active_owners,
            "total_owners": self.total_owners,
            "max_tiles_per_owner": self.max_tiles_per_owner,
            "residency": self.residency.to_dict(),
            "serial_phases": [phase.to_dict() for phase in self.serial_phases],
            "dispatch_envelope_source": self.dispatch_envelope_source,
        }

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "owner_kind": encode(self.owner_kind),
            "tiling_strategy": encode(self.tiling_strategy),
            "parallel_axis": encode(self.parallel_axis),
            "work_tiles": encode(self.work_tiles),
            "launched_owners": encode(self.launched_owners),
            "active_owners": encode(self.active_owners),
            "total_owners": encode(self.total_owners),
            "max_tiles_per_owner": encode(self.max_tiles_per_owner),
            "residency": encode(self.residency),
            "serial_phases": encode(self.serial_phases),
            "dispatch_envelope_source": encode(self.dispatch_envelope_source),
        }


_Choice = TypeVar("_Choice", bound=str | int)


def operator_choice(value: str | int, allowed: Iterable[_Choice]) -> _Choice:
    """Validate a declared enum value and retain the corresponding literal type."""
    for choice in allowed:
        if value == choice:
            return choice
    raise ModelingError(f"operator_choice_invalid:{value}")


@dataclass(frozen=True)
class SemanticRef:
    """A nullable/multi-valued model/subgraph/operator relationship."""

    kind: str
    name: str
    role: str = ""

    def __post_init__(self) -> None:
        if self.kind not in SEMANTIC_REF_KINDS:
            raise ModelingError(f"semantic_ref_kind_unknown:{self.kind}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelingError(f"semantic_ref_name_invalid:{self.kind}")
        if not isinstance(self.role, str):
            raise ModelingError(f"semantic_ref_role_invalid:{self.name}")

    def to_dict(self) -> JsonObject:
        return {"kind": self.kind, "name": self.name, "role": self.role}

    @property
    def key(self) -> tuple[str, str, str]:
        return self.kind, self.name, self.role


@dataclass(frozen=True)
class FieldDisposition:
    """How a transform handles one required input field.

    ``preserve`` keeps the same value/attribute; ``rewrite`` produces a new
    value with a conversion/materialisation; ``consume`` folds the field into
    the selected algorithm, work expression or constraint.  Rewrite/consume
    keep a locatable source relation.
    """

    field: str
    action: str
    source: str = ""
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field.strip():
            raise ModelingError("field_disposition_field_invalid")
        if self.action not in FIELD_ACTIONS:
            raise ModelingError(f"field_disposition_action_unknown:{self.action}")
        if not isinstance(self.source, str) or not isinstance(self.detail, str):
            raise ModelingError(f"field_disposition_metadata_invalid:{self.field}")
        if self.action in {"rewrite", "consume"} and not self.source:
            raise ModelingError(
                f"field_disposition_source_required:{self.action}:{self.field}")

    def to_dict(self) -> JsonObject:
        return {"field": self.field, "action": self.action,
                "source": self.source, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class _WorkItemFields:
    resource: str
    amount: float
    unit: str
    kind: str = "issued"
    source: str = "derived"


@dataclass(frozen=True, slots=True, init=False)
class WorkItem(_WorkItemFields):
    """One resource demand with an explicit unit and work class."""

    def __init__(
        self,
        resource: str,
        amount: float,
        unit: str,
        kind: str = "issued",
        source: str = "derived",
    ) -> None:
        if not isinstance(resource, str) or not resource.strip():
            raise ModelingError("work_item_resource_invalid")
        if isinstance(amount, bool):
            raise ModelingError(f"work_item_amount_invalid:{resource}")
        try:
            amount = float(amount)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelingError(f"work_item_amount_invalid:{resource}") from exc
        if not math.isfinite(amount) or amount < 0:
            raise ModelingError(f"work_item_amount_invalid:{resource}")
        if not isinstance(unit, str) or not unit.strip():
            raise ModelingError(f"work_item_unit_invalid:{resource}")
        if kind not in WORK_KINDS:
            raise ModelingError(f"work_item_kind_unknown:{kind}")
        if not isinstance(source, str):
            raise ModelingError(f"work_item_source_invalid:{resource}")
        _WorkItemFields.__init__(
            self,
            resource=resource, amount=amount, unit=unit, kind=kind, source=source,
        )

    def to_dict(self) -> JsonObject:
        return {"resource": self.resource, "amount": self.amount,
                "unit": self.unit, "kind": self.kind, "source": self.source}


@dataclass(frozen=True, slots=True)
class _WorkSetFields:
    items: tuple[WorkItem, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class WorkSet(_WorkSetFields):
    """A finite set of useful and issued work.

    At most one item of each ``(resource, kind)`` pair is allowed.  A resource
    keeps one native unit across useful/issued declarations.  ``service_work``
    returns only issued work, so declaring desirable work never silently adds
    device service.
    """

    def __init__(
        self,
        items: tuple[WorkItem, ...] = (),
    ) -> None:
        items = tuple(items)
        seen: set[tuple[str, str]] = set()
        units: dict[str, str] = {}
        for item in items:
            if not isinstance(item, WorkItem):
                raise ModelingError("work_set_item_invalid")
            key = item.resource, item.kind
            if key in seen:
                raise ModelingError(f"work_set_duplicate:{item.resource}:{item.kind}")
            seen.add(key)
            known = units.setdefault(item.resource, item.unit)
            if known != item.unit:
                raise ModelingError(f"work_set_unit_conflict:{item.resource}")
        _WorkSetFields.__init__(
            self,
            items=items,
        )

    def __bool__(self) -> bool:
        return bool(self.items)

    def by_resource(self, kind: str = "issued") -> dict[str, float]:
        return {item.resource: item.amount for item in self.items
                if item.kind == kind}

    def issued(self) -> tuple[WorkItem, ...]:
        return tuple(item for item in self.items if item.kind == "issued")

    def useful(self) -> tuple[WorkItem, ...]:
        return tuple(item for item in self.items if item.kind == "useful")

    def service_work(self) -> dict[str, float]:
        """Resource demand in Engine work units; useful work is not charged."""
        return self.by_resource("issued")

    def to_dict(self) -> JsonObject:
        return {"items": [item.to_dict() for item in self.items],
                "service_work": {key: value for key, value in self.service_work().items()},
                "useful_work": {key: value for key, value in self.by_resource("useful").items()}}


class ResourceEngineKwargs(TypedDict):
    policy: str


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    """Declared sharing/priority policy for one physical resource.

    Maps to the existing ``engine.Resource(policy=...)``: ``fair`` is
    work-conserving max-min sharing, ``fifo`` admits one task at a time in
    deterministic submission order.  ``priority`` is admission order only;
    the existing Engine never preempts a running task, so ``preemptive=True``
    is rejected rather than silently downgraded.
    """

    sharing: str = "fair"
    priority: int = 0
    preemptive: bool = False

    def __post_init__(self) -> None:
        if self.sharing not in {"fair", "fifo"}:
            raise ModelingError(f"resource_sharing_unknown:{self.sharing}")
        if not isinstance(self.priority, int) or isinstance(self.priority, bool) \
                or self.priority < 0:
            raise ModelingError("resource_priority_invalid")
        if not isinstance(self.preemptive, bool):
            raise ModelingError("resource_preemptive_invalid")
        if self.preemptive:
            raise ModelingError("resource_preemption_unsupported")

    def engine_kwargs(self) -> ResourceEngineKwargs:
        return {"policy": self.sharing}

    def to_dict(self) -> JsonObject:
        return {"sharing": self.sharing, "priority": self.priority,
                "preemptive": self.preemptive}


@dataclass(frozen=True, slots=True)
class _AllocationEffectFields:
    action: str
    name: str
    pool: str
    size: float
    units: tuple[int, ...] = (0,)
    unit: str = "bytes"
    lifetime: str = "stage"
    condition: str = ""


@dataclass(frozen=True, slots=True, init=False)
class AllocationEffect(_AllocationEffectFields):
    """One declared acquire/release of a pooled buffer or non-preemptive slot.

    A slot is a pool with ``size=1`` and unit capacity; a stage that acquires
    it keeps it until that stage completes (including declared latency), so
    waiting does not invent extra work.  ``lifetime`` names the boundary that
    owns the release.  ``prediction.program.stage_from_fragment`` converts the
    record to the existing Engine ``Allocation``.
    """

    def __init__(
        self,
        action: str,
        name: str,
        pool: str,
        size: float,
        units: tuple[int, ...] = (0,),
        unit: str = "bytes",
        lifetime: str = "stage",
        condition: str = "",
    ) -> None:
        if action not in {"acquire", "release"}:
            raise ModelingError(f"allocation_effect_action_unknown:{action}")
        if not isinstance(name, str) or not name.strip():
            raise ModelingError("allocation_effect_name_invalid")
        if not isinstance(pool, str) or not pool.strip():
            raise ModelingError(f"allocation_effect_pool_invalid:{name}")
        if isinstance(size, bool):
            raise ModelingError(f"allocation_effect_size_invalid:{name}")
        try:
            size = float(size)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelingError(f"allocation_effect_size_invalid:{name}") from exc
        if not math.isfinite(size) or size < 0:
            raise ModelingError(f"allocation_effect_size_invalid:{name}")
        units = tuple(units)
        if (not units or len(set(units)) != len(units)
                or any(not isinstance(unit, int) or isinstance(unit, bool)
                       or unit < 0 for unit in units)):
            raise ModelingError(f"allocation_effect_units_invalid:{name}")
        if not isinstance(unit, str) or not unit.strip():
            raise ModelingError(f"allocation_effect_unit_invalid:{name}")
        if lifetime not in {"stage", "slot", "program", "event"}:
            raise ModelingError(f"allocation_effect_lifetime_unknown:{lifetime}")
        if not isinstance(condition, str):
            raise ModelingError(f"allocation_effect_condition_invalid:{name}")
        _AllocationEffectFields.__init__(
            self,
            action=action, name=name, pool=pool, size=size, units=units, unit=unit, lifetime=lifetime,
            condition=condition,
        )

    @classmethod
    def acquire(cls, name: str, pool: str, size: float,
                units: tuple[int, ...] = (0,), *, unit: str = "bytes",
                lifetime: str = "stage",
                condition: str = "") -> AllocationEffect:
        return cls("acquire", name, pool, size, tuple(units), unit, lifetime,
                   condition)

    @classmethod
    def release(cls, name: str, pool: str, size: float,
                units: tuple[int, ...] = (0,), *, unit: str = "bytes",
                lifetime: str = "stage",
                condition: str = "") -> AllocationEffect:
        return cls("release", name, pool, size, tuple(units), unit, lifetime,
                   condition)

    def to_dict(self) -> JsonObject:
        return {"action": self.action, "name": self.name, "pool": self.pool,
                "size": self.size, "units": list(self.units), "unit": self.unit,
                "lifetime": self.lifetime, "condition": self.condition}


@dataclass(frozen=True, slots=True)
class ResourcePolicyEntry:
    resource: str
    policy: ResourcePolicy

    def __iter__(self) -> Iterator[str | ResourcePolicy]:
        yield self.resource
        yield self.policy


@dataclass(frozen=True, slots=True)
class _ProgramFragmentFields:
    name: str
    occurrence: Slot[Occurrence] = EMPTY_SLOT
    semantic_refs: tuple[SemanticRef, ...] = ()
    ports: PortSet = field(default_factory=PortSet)
    work: WorkSet = field(default_factory=WorkSet)
    policies: tuple[ResourcePolicyEntry, ...] = ()
    state_effects: tuple[StateEffect, ...] = ()
    field_effects: tuple[FieldDisposition, ...] = ()
    allocations: tuple[AllocationEffect, ...] = ()
    #: All issued resources in this fragment progress as one coupled flow.
    coupled: bool = False
    repeats: int = 1
    priority: int = 0
    notes: tuple[str, ...] = ()
    semantics: FragmentSemantics = EMPTY_FRAGMENT_SEMANTICS


@dataclass(frozen=True, slots=True, init=False)
class ProgramFragment(_ProgramFragmentFields):
    """Common declarative fragment consumed by model/framework/native adapters.

    It is a contract, not an executor: typed tensor/state/event ports,
    occurrence identity, semantic references, unit-bearing
    work, state/field effects and allocation effects.  The existing
    ``prediction.program.stage_from_fragment`` lowers its finite work and
    stage-scoped allocations onto ``Stage``; execution stays on the existing
    ``KernelProgram``/``Engine`` path.
    """

    def __init__(
        self,
        name: str,
        occurrence: Slot[Occurrence] = EMPTY_SLOT,
        semantic_refs: tuple[SemanticRef, ...] = (),
        ports: PortSet = _EMPTY_PORT_SET,
        work: WorkSet = WorkSet(),
        policies: Iterable[ResourcePolicyEntry | tuple[str, ResourcePolicy]] = (),
        state_effects: tuple[StateEffect, ...] = (),
        field_effects: tuple[FieldDisposition, ...] = (),
        allocations: tuple[AllocationEffect, ...] = (),
        coupled: bool = False,
        repeats: int = 1,
        priority: int = 0,
        notes: tuple[str, ...] = (),
        semantics: FragmentSemantics = EMPTY_FRAGMENT_SEMANTICS,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ModelingError("program_fragment_name_invalid")
        if occurrence.present and not isinstance(occurrence.value, Occurrence):
            raise ModelingError("program_fragment_occurrence_invalid")
        refs = tuple(semantic_refs)
        if not all(isinstance(ref, SemanticRef) for ref in refs):
            raise ModelingError("program_fragment_semantic_refs_invalid")
        semantic_refs = refs
        if not isinstance(ports, PortSet):
            raise ModelingError("program_fragment_ports_invalid")
        if not isinstance(work, WorkSet):
            raise ModelingError("program_fragment_work_invalid")
        policy_entries = tuple(
            item if isinstance(item, ResourcePolicyEntry) else ResourcePolicyEntry(str(item[0]), item[1])
            for item in policies
        )
        seen: set[str] = set()
        for entry in policy_entries:
            resource, policy = entry.resource, entry.policy
            if resource in seen or not isinstance(policy, ResourcePolicy):
                raise ModelingError(f"program_fragment_policy_invalid:{resource}")
            if resource not in work.by_resource("issued"):
                raise ModelingError(
                    f"program_fragment_policy_resource_unused:{resource}")
            seen.add(resource)
        effects = tuple(state_effects)
        if not all(isinstance(effect, StateEffect) for effect in effects):
            raise ModelingError("program_fragment_state_effects_invalid")
        commits: dict[str, StateEffect] = {}
        for effect in effects:
            if effect.action not in {"commit", "rollback"}:
                continue
            previous = commits.get(effect.target)
            if (previous is not None and previous.version != effect.version
                    and not (previous.arbiter and effect.arbiter)):
                raise ModelingError(
                    f"state_effect_conflict_requires_arbiter:{effect.target}")
            commits[effect.target] = effect
        state_effects = effects
        fields = tuple(field_effects)
        if not all(isinstance(effect, FieldDisposition) for effect in fields):
            raise ModelingError("program_fragment_field_effects_invalid")
        if len({effect.field for effect in fields}) != len(fields):
            raise ModelingError("program_fragment_field_effect_duplicate")
        field_effects = fields
        allocations = tuple(allocations)
        if not all(isinstance(effect, AllocationEffect) for effect in allocations):
            raise ModelingError("program_fragment_allocations_invalid")
        names = [effect.name for effect in allocations if effect.action == "acquire"]
        releases = [effect.name for effect in allocations if effect.action == "release"]
        if len(set(names)) != len(names) or len(set(releases)) != len(releases):
            raise ModelingError("program_fragment_allocation_duplicate")
        if not isinstance(coupled, bool):
            raise ModelingError("program_fragment_coupled_invalid")
        if not isinstance(repeats, int) or isinstance(repeats, bool) \
                or repeats < 1:
            raise ModelingError("program_fragment_repeats_invalid")
        if not isinstance(priority, int) or isinstance(priority, bool) \
                or priority < 0:
            raise ModelingError("program_fragment_priority_invalid")
        notes = tuple(notes)
        if not all(isinstance(note, str) for note in notes):
            raise ModelingError("program_fragment_notes_invalid")
        _ProgramFragmentFields.__init__(
            self,
            name=name, occurrence=occurrence, semantic_refs=semantic_refs, ports=ports,
            work=work, policies=policy_entries, state_effects=state_effects, field_effects=field_effects,
            allocations=allocations, coupled=coupled, repeats=repeats, priority=priority, notes=notes,
            semantics=semantics,
        )

    @property
    def service_work(self) -> dict[str, float]:
        """Issued work in Engine units; useful-only declarations are free."""
        return self.work.service_work()

    @property
    def stage_projection_blockers(self) -> tuple[str, ...]:
        """Semantics a single static ``Stage`` cannot execute or represent.

        ``prediction.program.stage_from_fragment`` must raise when this tuple
        is non-empty.  A caller that needs repeats, conditional/program-scoped
        allocations, state/field effects, resource policy or
        event-port binding consumes the complete ``ProgramFragment`` (also
        retained on ``Stage.fragment``) instead of a lossy projection.
        ``priority`` is not a blocker: ``Stage.prepare`` forwards it to the
        existing Engine's ready heap.
        """
        blockers: list[str] = []
        if self.repeats != 1:
            blockers.append("repeats")
        if self.policies:
            blockers.append("policies")
        if self.state_effects:
            blockers.append("state_effects")
        if self.field_effects:
            blockers.append("field_effects")
        # KernelProgram.start() has one generic ready event and no port
        # resolver.  Any declared event input names a specific event/readiness
        # generation, so it cannot be replaced by that generic ready.  A single
        # completion output can be represented by the returned Stage event;
        # commit/release/grant/record/wait or multiple completion outputs
        # require the T04 port binder.
        if self.ports.event_in:
            blockers.append("event_in")
        out_events = self.ports.event_out
        if out_events and (len(out_events) != 1
                           or out_events[0].event != "complete"
                           or out_events[0].direction not in {"out", "inout"}):
            blockers.append("event_out")
        for effect in self.allocations:
            if effect.lifetime not in {"stage", "slot"}:
                blockers.append("allocation_lifetime")
            if effect.condition:
                blockers.append("conditional_allocation")
        return tuple({name: True for name in blockers})

    @property
    def supports_stage_projection(self) -> bool:
        """True only when one static Stage can carry every declared semantic."""
        return not self.stage_projection_blockers

    def policy(self, resource: str) -> ResourcePolicy:
        for entry in self.policies:
            if entry.resource == resource:
                return entry.policy
        return ResourcePolicy()

    def to_dict(self) -> JsonObject:
        return {
            "name": self.name,
            "occurrence": project_json(self.occurrence.value.to_dict()) if self.occurrence.present else JsonNull.NULL,
            "semantic_refs": [ref.to_dict() for ref in self.semantic_refs],
            **({"semantics": project_json(self.semantics)} if self.semantics != EMPTY_FRAGMENT_SEMANTICS else {}),
            "ports": project_json(self.ports.to_dict()), "work": self.work.to_dict(),
            "policies": {entry.resource: entry.policy.to_dict() for entry in self.policies},
            "state_effects": [project_json(effect.to_dict()) for effect in self.state_effects],
            "field_effects": [effect.to_dict() for effect in self.field_effects],
            "allocations": [effect.to_dict() for effect in self.allocations],
            "coupled": self.coupled,
            "repeats": self.repeats, "priority": self.priority,
            "notes": list(self.notes),
        }



@dataclass(frozen=True, slots=True)
class _OpSpecFields:
    op_id: str
    family: str
    phase: str
    stage: int
    layer: int
    requests: tuple[str, ...]
    semantic_shape: tuple[int, ...]
    local_shape: tuple[int, ...]
    padded_shape: tuple[int, ...]
    launch_shape: tuple[int, ...]
    flops: float = 0.0
    hbm_bytes: float = 0.0
    mte2_bytes: float = 0.0
    mte3_bytes: float = 0.0
    vector_ops: float = 0.0
    link_bytes: float = 0.0
    link_scope: str = "d2d"
    deps: tuple[str, ...] = ()
    recipe: str = ""
    coverage: str = "decomposed"
    notes: tuple[str, ...] = ()
    dtype: str = ""
    layout: str = "contiguous"
    #: Declared return quantities beyond the primary output (e.g. the
    #: ``softmax_max``/``softmax_sum`` partials an LSE merge consumes).  An op
    #: that omits this declares no mergeable partial; a merge consumer must
    #: name the quantities it reads or it is not a valid composition.
    returns: tuple[str, ...] = ()
    #: Declared device stream for this op (``main``/``aux``), when the lowering
    #: can state it from the runtime (V4/V4.1 attention path).  Empty means the
    #: default main stream is used, including its ordering edges.  Streams
    #: are ordering relations, never capacity-1 resources.
    stream: str = ""
    #: A source call expands into kernels before pricing and host submission.
    #: Both source boundaries require an exact planner; empty is semantic work.
    source_boundary: Literal["", "kernel", "call"] = ""
    #: Executable birth bindings populated once hardware/tiler lowering resolves.
    precision_abi: Slot[TensorPrecisionABI] = EMPTY_SLOT
    kernel_binding: Slot[KernelBinding] = EMPTY_SLOT
    owner_schedule: Slot[OwnerScheduleSpec] = EMPTY_SLOT
    kv_pointwise_kind: Slot[KvPointwiseKind] = EMPTY_SLOT
    speculative_role: Slot[SpeculativeRole] = EMPTY_SLOT

    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT
    quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT
    provenance: OpaqueProvenance = EMPTY_PROVENANCE
    #: Per-precision work on the same matrix resource.
    matrix_flops_typed: tuple[DTypeFlops, ...] = ()
    #: Logical port precision requirements prior to executable birth.
    port_precision_reqs: tuple[PortPrecisionReq, ...] = ()
    contraction_members: tuple[OpSpec, ...] = ()


CaptureReplayDeclaration = PhysicalCaptureDeclaration

@dataclass(frozen=True, slots=True, init=False)
class OpSpec(_OpSpecFields):
    """Operator declaration with INV-SEMANTIC-FACTORIZATION.

    The causal projection includes typed executable declarations and algebraic
    semantics. Opaque evidence travels on the operator alongside that projection.
    """

    def __init__(
        self,
        op_id: str,
        family: str,
        phase: str,
        stage: int,
        layer: int,
        requests: tuple[str, ...],
        semantic_shape: tuple[int, ...],
        local_shape: tuple[int, ...],
        padded_shape: tuple[int, ...],
        launch_shape: tuple[int, ...],
        flops: float = 0.0,
        hbm_bytes: float = 0.0,
        mte2_bytes: float = 0.0,
        mte3_bytes: float = 0.0,
        vector_ops: float = 0.0,
        link_bytes: float = 0.0,
        link_scope: str = "d2d",
        deps: tuple[str, ...] = (),
        recipe: str = "",
        coverage: str = "decomposed",
        notes: tuple[str, ...] = (),
        dtype: str = "",
        layout: str = "contiguous",
        returns: tuple[str, ...] = (),
        stream: str = "",
        matrix_flops: tuple[tuple[str, float], ...] = (),
        source_boundary: Literal["", "kernel", "call"] = "",
        precision_abi: Slot[TensorPrecisionABI] = EMPTY_SLOT,
        kernel_binding: Slot[KernelBinding] = EMPTY_SLOT,
        owner_schedule: Slot[OwnerScheduleSpec] = EMPTY_SLOT,
        kv_pointwise_kind: Slot[KvPointwiseKind] = EMPTY_SLOT,
        speculative_role: Slot[SpeculativeRole] = EMPTY_SLOT,
        *,
        semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
        capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
        ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
        quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
        sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
        execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
        provenance: OpaqueProvenance = EMPTY_PROVENANCE,
        #: Per-precision work on the same matrix resource.
    matrix_flops_typed: tuple[DTypeFlops, ...] = (),
        port_precision_reqs: tuple[PortPrecisionReq, ...] = (),
        contraction_members: tuple[OpSpec, ...] = (),
    ) -> None:
        # A single precision uses the scalar work count, including after a
        # sharding pass replaces just flops. Mixed work needs an explicit split.
        if matrix_flops_typed:
            matrix_flops = tuple((item.dtype.value, item.flops) for item in matrix_flops_typed)
        portions: dict[str, float] = {}
        for precision, amount in matrix_flops:
            portions[precision] = portions.get(precision, 0) + _nonneg_finite(amount, "matrix_flops_invalid")
        declared = sum(portions.values())
        total = _nonneg_finite(flops, "matrix_flops_invalid")
        if not portions:
            work_dtype = (precision_abi.value.compute_dtype if precision_abi.present else "") or dtype
            if total and work_dtype:
                portions[work_dtype] = total
        elif len(matrix_flops) == 1:
            portions[next(iter(portions))] = total
        elif not math.isclose(declared, total):
            raise ModelingError(f"matrix_flops_total_mismatch:{op_id}")
        else:
            total = declared
        flops = total
        matrix_flops = tuple(sorted((k, v) for k, v in portions.items() if v))
        matrix_flops_typed = dtype_flop_entries(matrix_flops)
        _OpSpecFields.__init__(
            self,
            op_id=op_id, family=family, phase=phase, stage=stage, layer=layer, requests=requests,
            semantic_shape=semantic_shape, local_shape=local_shape, padded_shape=padded_shape,
            launch_shape=launch_shape, flops=flops, hbm_bytes=hbm_bytes, mte2_bytes=mte2_bytes,
            mte3_bytes=mte3_bytes, vector_ops=vector_ops, link_bytes=link_bytes, link_scope=link_scope,
            deps=deps, recipe=recipe, coverage=coverage, notes=notes, dtype=dtype,
            layout=layout, returns=returns, stream=stream,
            source_boundary=source_boundary,
            precision_abi=precision_abi, kernel_binding=kernel_binding, owner_schedule=owner_schedule,
            kv_pointwise_kind=kv_pointwise_kind, speculative_role=speculative_role,
            semantics=semantics, capture=capture, ports=ports, quant=quant, sharding=sharding,
            execution=execution, provenance=provenance, matrix_flops_typed=matrix_flops_typed,
            port_precision_reqs=port_precision_reqs,
            contraction_members=contraction_members,
        )

    @property
    def matrix_flops(self) -> tuple[tuple[str, float], ...]:
        return tuple((item.dtype.value, item.flops) for item in self.matrix_flops_typed)

    def semantic_projection(self) -> JsonObject:
        """Canonical causal fields for an operator, independent of diagnostic evidence."""
        encode = canonical_json_value
        return {
            "op_id": encode(self.op_id), "family": encode(self.family), "phase": encode(self.phase),
            "stage": encode(self.stage), "layer": encode(self.layer), "requests": encode(self.requests),
            "semantic_shape": encode(self.semantic_shape), "local_shape": encode(self.local_shape),
            "padded_shape": encode(self.padded_shape), "launch_shape": encode(self.launch_shape),
            "flops": encode(self.flops), "hbm_bytes": encode(self.hbm_bytes),
            "mte2_bytes": encode(self.mte2_bytes), "mte3_bytes": encode(self.mte3_bytes),
            "vector_ops": encode(self.vector_ops), "link_bytes": encode(self.link_bytes),
            "link_scope": encode(self.link_scope), "deps": encode(self.deps), "recipe": encode(self.recipe),
            "dtype": encode(self.dtype), "layout": encode(self.layout), "returns": encode(self.returns),
            "stream": encode(self.stream), "source_boundary": encode(self.source_boundary),
            "precision_abi": self.precision_abi.value.wire_fields(encode) if self.precision_abi.present else JsonNull.NULL,
            "kernel_binding": self.kernel_binding.value.wire_fields(encode) if self.kernel_binding.present else JsonNull.NULL,
            "owner_schedule": self.owner_schedule.value.wire_fields(project_json) if self.owner_schedule.present else JsonNull.NULL,
            "kv_pointwise_kind": encode(self.kv_pointwise_kind), "speculative_role": encode(self.speculative_role),
            "semantics": encode(self.semantics), "capture": encode(self.capture),
            "ports": encode(self.ports), "quant": encode(self.quant), "sharding": encode(self.sharding),
            "execution": encode(self.execution),
            "matrix_flops": encode(self.matrix_flops),
            "port_precision_reqs": encode(self.port_precision_reqs),
            "contraction_members": [member.semantic_projection() for member in self.contraction_members],
        }

    def with_semantics(self, semantics: OpAlgebraicSemantics) -> OpSpec:
        return replace(self, semantics=Slot.of(semantics))

    def with_capture(self, capture: PhysicalCaptureDeclaration) -> OpSpec:
        return replace(self, capture=Slot.of(capture))

    def with_ports(self, ports: OpPortContract) -> OpSpec:
        return replace(self, ports=ports)

    def with_quant(self, quant: OpQuantContract) -> OpSpec:
        return replace(self, quant=quant)

    def with_sharding(self, sharding: OpShardingContract) -> OpSpec:
        return replace(self, sharding=sharding)

    def with_execution(self, execution: OpExecutionContract) -> OpSpec:
        return replace(self, execution=execution)

    def with_provenance(self, provenance: OpaqueProvenance) -> OpSpec:
        return replace(self, provenance=provenance)

    @property
    def plan_required(self) -> bool:
        return bool(self.source_boundary)

    @property
    def is_executable_bound(self) -> bool:
        return self.precision_abi.present and self.kernel_binding.present

    def require_executable_binding(self) -> tuple[TensorPrecisionABI, KernelBinding]:
        """Assert non-empty executable birth bindings (precision ABI + kernel binding)."""
        if not self.precision_abi.present:
            raise ModelingError(f"op_missing_precision_abi:{self.op_id}")
        if not self.kernel_binding.present:
            raise ModelingError(f"op_missing_kernel_binding:{self.op_id}")
        return self.precision_abi.value, self.kernel_binding.value

    @property
    def capture_replay(self) -> CaptureReplayDeclaration:
        """Return the replay declaration with its owning layer."""
        capture = self.capture.value_or(CaptureReplayDeclaration())
        return capture if capture.layer.present else replace(capture, layer=Slot.of(self.layer))

    def with_source_call_capture(self, source: OpSpec) -> OpSpec:
        """Inherit source-call capture facts when the expanded kernel omits them."""
        source_capture = source.capture_replay
        kernel = self.capture_replay
        return self.with_capture(replace(
            kernel,
            producer_scope=kernel.producer_scope or source_capture.producer_scope,
            draft_step=kernel.draft_step if kernel.draft_step.present else source_capture.draft_step,
            spec_module_idx=kernel.spec_module_idx if kernel.spec_module_idx.present else source_capture.spec_module_idx,
            graph_captured=kernel.graph_captured if kernel.graph_captured.present else source_capture.graph_captured,
            capture_split_source=kernel.capture_split_source if kernel.capture_split_source.present else Slot.of(
                CaptureSplitSource(OpFamilyId(source.family), source.recipe),
            ),
        ))

    @property
    def contraction_source_ids(self) -> tuple[str, ...]:
        """Return original occurrences in the atomic fusion's declared order."""
        fusion = self.execution.fusion
        typed = fusion.fusion_boundary if fusion.fusion_boundary.present else fusion.transform_boundary
        if typed.present and typed.value.replaced_occurrences:
            return tuple(dict.fromkeys(typed.value.replaced_occurrences, False))
        if fusion.fusion_semantic_ids:
            return tuple(dict.fromkeys(fusion.fusion_semantic_ids, False))
        return (self.op_id,)

    @classmethod
    def from_fusion_phase(cls, record: Mapping[str, JsonValue]) -> OpSpec:
        """Restore a lowered phase from a native fusion work record."""
        phase = _FusionFields.from_mapping(record)
        matrix = tuple((key, wire_number(value, key))
                       for key, value in phase.mapping("matrix_flops").items())
        return cls(
            op_id=phase.text("op_id"), family=phase.text("family"), phase=phase.text("phase"),
            stage=phase.integer("stage"), layer=phase.integer("layer"),
            requests=phase.texts("requests"), semantic_shape=phase.shape("semantic_shape"),
            local_shape=phase.shape("local_shape"), padded_shape=phase.shape("padded_shape"),
            launch_shape=phase.shape("launch_shape"),
            flops=(sum(amount for _, amount in matrix)
                   if is_wire_null(record.get("flops", JsonNull.NULL)) else phase.number("flops")),
            hbm_bytes=phase.number("hbm_bytes"), mte2_bytes=phase.number("mte2_bytes"),
            mte3_bytes=phase.number("mte3_bytes"), vector_ops=phase.number("vector_ops"),
            link_bytes=phase.number("link_bytes"), link_scope=phase.text("link_scope", "d2d"),
            deps=phase.texts("deps"), recipe=phase.text("recipe"),
            coverage=phase.text("coverage", "decomposed"),
            notes=phase.texts("notes"), dtype=phase.text("dtype"),
            layout=phase.text("layout", "contiguous"), returns=phase.texts("returns"),
            stream=phase.text("stream"), matrix_flops=matrix,
            source_boundary=phase.literal("source_boundary", _SOURCE_BOUNDARIES, ""),
            port_precision_reqs=tuple(
                PortPrecisionReq(PortName(row.text("port")), DTypeCode(row.text("dtype")))
                for value in wire_array(record.get("port_precision_reqs", []), "port_precision_reqs")
                for row in (_FusionFields.from_mapping(wire_mapping(value, "port_precision_reqs")),)
            ),
            precision_abi=phase.subrecord("precision_abi", _decode_phase_precision),
            kernel_binding=phase.subrecord("kernel_binding", _decode_phase_binding),
            owner_schedule=phase.subrecord("owner_schedule", _decode_phase_schedule),
            kv_pointwise_kind=phase.literal_slot("kv_pointwise_kind", _KV_POINTWISE_KINDS),
            speculative_role=phase.literal_slot("speculative_role", _SPECULATIVE_ROLES),
        )

    def to_dict(self, *, include_work: bool = True) -> JsonObject:
        payload: JsonObject = {
            "op_id": self.op_id, "family": self.family, "phase": self.phase,
            "stage": self.stage, "layer": self.layer,
            "requests": list(self.requests),
            "semantic_shape": list(self.semantic_shape),
            "local_shape": list(self.local_shape),
            "padded_shape": list(self.padded_shape),
            "launch_shape": list(self.launch_shape),
            "recipe": self.recipe, "deps": list(self.deps),
            "dtype": self.dtype, "layout": self.layout,
            "coverage": self.coverage, "notes": list(self.notes),
        }
        payload.update(self._typed_wire_fields(project_json))
        if self.returns:
            payload["returns"] = list(self.returns)
        if self.plan_required:
            payload["source_boundary"] = self.source_boundary
        if self.stream:
            payload["stream"] = self.stream
        if self.precision_abi.present:
            payload["precision_abi"] = self.precision_abi.value.to_dict()
        if self.kernel_binding.present:
            payload["kernel_binding"] = self.kernel_binding.value.to_dict()
        if self.owner_schedule.present:
            payload["owner_schedule"] = self.owner_schedule.value.to_dict()
        if self.kv_pointwise_kind.present:
            payload["kv_pointwise_kind"] = self.kv_pointwise_kind.value
        if self.speculative_role.present:
            payload["speculative_role"] = self.speculative_role.value
        if include_work:
            payload.update({
                "flops": self.flops, "hbm_bytes": self.hbm_bytes,
                "mte2_bytes": self.mte2_bytes, "mte3_bytes": self.mte3_bytes,
                "vector_ops": self.vector_ops, "link_bytes": self.link_bytes,
                "link_scope": self.link_scope,
            })
            if self.matrix_flops:
                payload["matrix_flops"] = dict(self.matrix_flops)
        return payload

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "op_id": encode(self.op_id),
            "family": encode(self.family),
            "phase": encode(self.phase),
            "stage": encode(self.stage),
            "layer": encode(self.layer),
            "requests": encode(self.requests),
            "semantic_shape": encode(self.semantic_shape),
            "local_shape": encode(self.local_shape),
            "padded_shape": encode(self.padded_shape),
            "launch_shape": encode(self.launch_shape),
            "flops": encode(self.flops),
            "hbm_bytes": encode(self.hbm_bytes),
            "mte2_bytes": encode(self.mte2_bytes),
            "mte3_bytes": encode(self.mte3_bytes),
            "vector_ops": encode(self.vector_ops),
            "link_bytes": encode(self.link_bytes),
            "link_scope": encode(self.link_scope),
            "deps": encode(self.deps),
            "recipe": encode(self.recipe),
            "coverage": encode(self.coverage),
            "notes": encode(self.notes),
            "dtype": encode(self.dtype),
            "layout": encode(self.layout),
            "returns": encode(self.returns),
            "stream": encode(self.stream),
            "matrix_flops": encode(self.matrix_flops),
            "source_boundary": encode(self.source_boundary),
            "precision_abi": encode(self.precision_abi),
            "kernel_binding": encode(self.kernel_binding),
            "owner_schedule": encode(self.owner_schedule),
            "kv_pointwise_kind": encode(self.kv_pointwise_kind),
            "speculative_role": encode(self.speculative_role),
            **self._typed_wire_fields(encode),
        }

    def _typed_wire_fields(self, encode: WireEncoder) -> JsonObject:
        fields: JsonObject = {}
        if self.contraction_members:
            fields["contraction_members"] = [member.wire_fields(encode) for member in self.contraction_members]
        if self.semantics.present:
            fields["semantics"] = encode(self.semantics)
        if self.capture.present:
            fields["capture"] = encode(self.capture)
        if self.ports != EMPTY_OP_PORT_CONTRACT:
            fields["ports"] = encode(self.ports)
        if self.quant != EMPTY_OP_QUANT_CONTRACT:
            fields["quant"] = encode(self.quant)
        if self.sharding != EMPTY_OP_SHARDING_CONTRACT:
            fields["sharding"] = encode(self.sharding)
        if self.execution != EMPTY_OP_EXECUTION_CONTRACT:
            fields["execution"] = encode(self.execution)
        if self.matrix_flops_typed:
            fields["matrix_flops_typed"] = encode(self.matrix_flops_typed)
        if self.port_precision_reqs:
            fields["port_precision_reqs"] = encode(self.port_precision_reqs)
        return fields


_SourceBoundary = Literal["", "kernel", "call"]
_SOURCE_BOUNDARIES: tuple[_SourceBoundary, ...] = ("", "kernel", "call")
_Value = TypeVar("_Value")
_LiteralValue = TypeVar("_LiteralValue", bound=str)


def _require_text(value: JsonValue, key: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(f"invalid_fusion_phase:{key}")
    return value


def _read_literal(value: JsonValue, allowed: Iterable[_LiteralValue], key: str) -> _LiteralValue:
    for candidate in allowed:
        if value == candidate:
            return candidate
    raise ModelingError(f"invalid_fusion_phase:{key}")


@dataclass(frozen=True, slots=True)
class _WireField:
    name: str
    value: _FrozenWireValue


_FrozenWireValue: TypeAlias = (
    "JsonNull | bool | int | float | str | tuple[_FrozenWireValue, ...] | _WireRecord"
)


def _freeze_wire_value(value: JsonValue) -> _FrozenWireValue:
    if isinstance(value, dict):
        return _WireRecord.from_mapping(value)
    if isinstance(value, (tuple, list)):
        return tuple(map(_freeze_wire_value, value))
    return value


def _thaw_wire_value(value: _FrozenWireValue) -> JsonValue:
    if isinstance(value, _WireRecord):
        return dict(value)
    if isinstance(value, tuple):
        return list(map(_thaw_wire_value, value))
    return value


@dataclass(frozen=True, slots=True, eq=False)
class _WireRecord(Mapping[str, JsonValue]):
    """Immutable snapshot of a diagnostic or ingress wire object."""

    fields: tuple[_WireField, ...]

    @classmethod
    def from_mapping(cls, values: Mapping[str, JsonValue]) -> _WireRecord:
        return cls(tuple(_WireField(name, _freeze_wire_value(value)) for name, value in values.items()))

    def __getitem__(self, key: str) -> JsonValue:
        for entry in self.fields:
            if entry.name == key:
                return _thaw_wire_value(entry.value)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (entry.name for entry in self.fields)

    def __len__(self) -> int:
        return len(self.fields)

    def to_dict(self) -> JsonObject:
        return {entry.name: _thaw_wire_value(entry.value) for entry in self.fields}


@dataclass(frozen=True, slots=True)
class _FusionFields:
    values: _WireRecord

    @classmethod
    def from_mapping(cls, values: Mapping[str, JsonValue]) -> _FusionFields:
        return cls(_WireRecord.from_mapping(values))

    def text(self, key: str, default: str = "") -> str:
        return _require_text(self.values.get(key, default), key)

    def texts(self, key: str) -> tuple[str, ...]:
        return tuple(_require_text(value, key) for value in wire_array(self.values.get(key, []), key))

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(wire_integer(value, key) for value in wire_array(self.values.get(key, []), key))

    def integer(self, key: str) -> int:
        return wire_integer(self.values[key], key)

    def number(self, key: str) -> float:
        return wire_number(self.values.get(key, 0.0), key)

    def mapping(self, key: str) -> JsonObject:
        return wire_mapping(self.values.get(key, {}), key)

    def literal(self, key: str, allowed: Iterable[_LiteralValue], default: str = "") -> _LiteralValue:
        return _read_literal(self.values.get(key, default), allowed, key)

    def literal_slot(self, key: str, allowed: Iterable[_LiteralValue]) -> Slot[_LiteralValue]:
        value = self.values.get(key, JsonNull.NULL)
        return EMPTY_SLOT if is_wire_null(value) else Slot.of(_read_literal(value, allowed, key))

    def scalar_slot(self, key: str, kind: type[_Value]) -> Slot[_Value]:
        value = self.values.get(key, JsonNull.NULL)
        if is_wire_null(value):
            return EMPTY_SLOT
        if isinstance(value, kind) and (kind is bool or not isinstance(value, bool)):
            return Slot.of(value)
        raise ModelingError(f"invalid_fusion_phase:{key}")

    def resource_id(self, key: str) -> Slot[ResourceKey]:
        value = self.values.get(key, JsonNull.NULL)
        if is_wire_null(value):
            return EMPTY_SLOT
        if isinstance(value, str):
            return Slot.of(ResourceKey(value))
        return Slot.of(ResourceKey(_FusionFields.from_mapping(wire_mapping(value, key)).text("value")))

    def subrecord(self, key: str, decode: Callable[[_FusionFields], _Value]) -> Slot[_Value]:
        value = self.values.get(key, JsonNull.NULL)
        return EMPTY_SLOT if is_wire_null(value) else Slot.of(decode(_FusionFields.from_mapping(wire_mapping(value, key))))


def _decode_phase_weight_quant(row: _FusionFields) -> WeightQuantContract:
    return WeightQuantContract(
        dynamic_act=row.scalar_slot("dynamic_act", bool), msd_scale_bias=row.scalar_slot("msd_scale_bias", bool),
        pack_format=row.scalar_slot("pack_format", str).map(op_enums.parse_weight_pack_format), quant_format_id=row.resource_id("quant_format_id"),
        quant_mode=row.scalar_slot("quant_mode", str).map(op_enums.parse_quant_mode), packed_fp4_per_byte=row.scalar_slot("packed_fp4_per_byte", int),
        packed_int4_per_byte=row.scalar_slot("packed_int4_per_byte", int),
        second_level_scale_bits=row.scalar_slot("second_level_scale_bits", int),
        transform_bytes=row.scalar_slot("transform_bytes", int), weight_only_bits=row.scalar_slot("weight_only_bits", int),
        storage_scale_format=row.scalar_slot("storage_scale_format", str).map(op_enums.parse_scale_format),
    )


def _decode_phase_precision(row: _FusionFields) -> TensorPrecisionABI:
    return TensorPrecisionABI(
        linear_method=row.literal("linear_method", LINEAR_METHODS),
        input_dtype=row.text("input_dtype"), weight_dtype=row.text("weight_dtype"),
        output_dtype=row.text("output_dtype"), compute_dtype=row.text("compute_dtype"),
        accum_dtype=row.text("accum_dtype", "fp32"), weight_layout=row.text("weight_layout", "ND"),
        weight_block=row.shape("weight_block"), weight_scale_dtype=row.text("weight_scale_dtype"),
        weight_scale_bytes=row.integer("weight_scale_bytes"),
        act_group_size=row.integer("act_group_size"), act_scale_dtype=row.text("act_scale_dtype"),
        act_scale_pack=row.text("act_scale_pack"),
        explicit_cast_on_entry=row.text("explicit_cast_on_entry"),
        explicit_cast_on_exit=row.text("explicit_cast_on_exit"),
        activation_quant_mode=row.literal("activation_quant_mode", _QUANT_MODES, "none"),
        weight_offset_dtype=row.text("weight_offset_dtype"),
        weight_quant=row.subrecord("weight_quant", _decode_phase_weight_quant).value_or(EMPTY_WEIGHT_QUANT_CONTRACT),
    )


def _decode_phase_source(row: _FusionFields) -> SourceRef:
    return SourceRef(
        row.text("repository"), row.text("revision"), row.text("relative_path"), row.text("source_sha256"),
    )


def _decode_phase_binding(row: _FusionFields) -> KernelBinding:
    return KernelBinding(
        row.text("kernel_id"), row.literal("backend", KERNEL_BACKENDS), row.text("arch_family"),
        row.text("submodule"), row.text("macro_module"),
        readiness=row.literal("readiness", KERNEL_READINESS_VALUES),
        source_ref=row.subrecord("source_ref", _decode_phase_source),
        recipe_id=row.text("recipe_id"), template_id=row.text("template_id"),
    )


def _decode_phase_schedule(row: _FusionFields) -> OwnerScheduleSpec:
    residency = _FusionFields.from_mapping(row.mapping("residency"))
    phases = (
        _FusionFields.from_mapping(wire_mapping(value, "serial_phases"))
        for value in wire_array(row.values.get("serial_phases", []), "serial_phases")
    )
    return OwnerScheduleSpec(
        owner_kind=row.literal("owner_kind", OWNER_KINDS),
        tiling_strategy=row.text("tiling_strategy"), parallel_axis=row.text("parallel_axis"),
        work_tiles=row.integer("work_tiles"), launched_owners=row.integer("launched_owners"),
        active_owners=row.integer("active_owners"), total_owners=row.integer("total_owners"),
        max_tiles_per_owner=row.integer("max_tiles_per_owner"),
        residency=OwnerMemoryResidency(
            ub_live_bytes=residency.integer("ub_live_bytes"),
            ub_capacity_bytes=residency.integer("ub_capacity_bytes"),
            spill_reload_passes=residency.integer("spill_reload_passes"),
            owner_mte2_bytes=residency.number("owner_mte2_bytes"),
            owner_mte3_bytes=residency.number("owner_mte3_bytes"),
            shared_hbm_read_bytes=residency.number("shared_hbm_read_bytes"),
            shared_hbm_write_bytes=residency.number("shared_hbm_write_bytes"),
            l2_admission_mode=residency.literal("l2_admission_mode", L2_ADMISSION_MODES, "reuse"),
        ),
        serial_phases=tuple(
            SerialPhaseSpec(
                name=phase.text("name"), pipe=phase.literal("pipe", SERIAL_PHASE_PIPES),
                owner_work=phase.number("owner_work"), unit=phase.literal("unit", SERIAL_PHASE_UNITS),
                dependent_chain_steps=phase.integer("dependent_chain_steps"),
                overlap_with=phase.texts("overlap_with"),
            ) for phase in phases
        ),
        dispatch_envelope_source=row.text("dispatch_envelope_source"),
    )


@dataclass(frozen=True)
class RoutingStats:
    routing_tokens: float
    local_experts: int
    slowest_rank_tokens: float
    local_padded_tokens: float
    capacity_per_expert: float
    dropped_tokens: float
    distribution: str
    local_routing_tokens: float = 0.0
    global_scale: float = 1.0
    local_expert_counts: tuple[int, ...] = ()
    #: Logical (unpadded) rows per local expert.  ``local_expert_counts``
    #: retains the declared aligned implementation view;
    #: the served grouped shape uses this field so the op's M is the real
    #: routed row count, not the graph-bucket or per-expert padding cap.
    local_expert_logical_counts: tuple[int, ...] = ()
    #: Expected number of this rank's local experts that receive at least one
    #: routed token in the iteration.  A decode step with one token and top-k=6
    #: does not read all 96 local expert weight matrices; a grouped GEMM that
    #: skips the zero-token experts streams only the active ones.  Derived from
    #: the declared routing distribution and the EP group's routed-token volume,
    #: never from a measured latency.
    active_local_experts: float = 0.0
    #: Binomial inclusion moments: expected active experts and expected
    #: aligned rows.  These are statistical work identities, not integer shapes.
    expected_active_experts: float = 0.0
    expected_padded_rows: Slot[float] = EMPTY_SLOT
    expected_padded_rows_status: str = "unknown"
    #: Global expert ids of the rank whose counts are reported, in local order.
    local_expert_ids: tuple[int, ...] = ()

    def to_dict(self) -> JsonObject:
        return {
            "routing_tokens": self.routing_tokens,
            "local_routing_tokens": self.local_routing_tokens,
            "global_scale": self.global_scale,
            "local_expert_counts": list(self.local_expert_counts),
            **({"local_expert_logical_counts": list(self.local_expert_logical_counts)}
               if self.local_expert_logical_counts else {}),
            **({"active_local_experts": self.active_local_experts}
               if self.active_local_experts > 0.0 else {}),
            "local_experts": self.local_experts,
            **({"local_expert_ids": list(self.local_expert_ids)}
               if self.local_expert_ids else {}),
            "slowest_rank_tokens": self.slowest_rank_tokens,
            "local_padded_tokens": self.local_padded_tokens,
            "capacity_per_expert": self.capacity_per_expert,
            "dropped_tokens": self.dropped_tokens,
            "distribution": self.distribution,
        }


@dataclass(frozen=True, slots=True)
class ContextParallelIterationWork:
    """Rank-local context-parallel work before physical lowering."""

    strategy: str
    pcp: int
    dcp: int
    logical_pairs: int
    local_pairs: int
    local_rows: int

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "strategy": encode(self.strategy), "pcp": encode(self.pcp), "dcp": encode(self.dcp),
            "logical_pairs": encode(self.logical_pairs), "local_pairs": encode(self.local_pairs),
            "local_rows": encode(self.local_rows),
        }


@dataclass(frozen=True, slots=True)
class _IterationWorkFields:
    ops: tuple[OpSpec, ...]
    plan: IterationPlan
    stage_count: int
    valid_tokens: int
    padded_tokens: int
    graph_bucket: Slot[int]
    mode: str
    recipe: str
    routing: Slot[RoutingStats] = EMPTY_SLOT
    recipe_guard_entries: tuple[_WireRecord, ...] = ()
    notes: tuple[str, ...] = ()
    #: Replay scope for this iteration: ``none``, ``full`` or ``piecewise``.
    #: PIECEWISE captures the non-attention subgraph and leaves attention/split
    #: ops eager; it is never a whole-iteration FULL claim.
    replay_scope: str = ""
    #: Declared splitting_ops for PIECEWISE; ``None`` uses the target default
    #: attention boundary.
    splitting_ops: Slot[tuple[str, ...]] = EMPTY_SLOT
    #: Rank-local token count when the execution plan splits the batch (PCP).
    #: ``valid_tokens`` stays the client-visible global count so throughput and
    #: padding accounting are not rewritten by a rank-local view.
    local_tokens: int = 0
    implementation_selection_entries: tuple[_WireRecord, ...] = ()
    context_parallel_work: Slot[ContextParallelIterationWork] = EMPTY_SLOT
    context_parallel_collectives: tuple[OpShardingContract, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class IterationWork(_IterationWorkFields):
    def __init__(
        self,
        ops: tuple[OpSpec, ...],
        plan: IterationPlan,
        stage_count: int,
        valid_tokens: int,
        padded_tokens: int,
        graph_bucket: Slot[int],
        mode: str,
        recipe: str,
        routing: Slot[RoutingStats] = EMPTY_SLOT,
        recipe_guards: Iterable[Mapping[str, JsonValue]] | None = None,
        notes: tuple[str, ...] = (),
        replay_scope: str = '',
        splitting_ops: Slot[tuple[str, ...]] = EMPTY_SLOT,
        local_tokens: int = 0,
        implementation_selections: Iterable[Mapping[str, JsonValue]] | None = None,
        context_parallel_work: Slot[ContextParallelIterationWork] = EMPTY_SLOT,
        context_parallel_collectives: tuple[OpShardingContract, ...] = (),
        *,
        recipe_guard_entries: tuple[_WireRecord, ...] = (),
        implementation_selection_entries: tuple[_WireRecord, ...] = (),
    ) -> None:
        _IterationWorkFields.__init__(
            self,
            ops=ops,
            plan=plan,
            stage_count=stage_count,
            valid_tokens=valid_tokens,
            padded_tokens=padded_tokens,
            graph_bucket=graph_bucket,
            mode=mode,
            recipe=recipe,
            routing=routing,
            recipe_guard_entries=tuple(map(_WireRecord.from_mapping, recipe_guards)) if recipe_guards is not None else recipe_guard_entries,
            notes=notes,
            replay_scope=replay_scope,
            splitting_ops=splitting_ops,
            local_tokens=local_tokens,
            implementation_selection_entries=tuple(map(_WireRecord.from_mapping, implementation_selections)) if implementation_selections is not None else implementation_selection_entries,
            context_parallel_work=context_parallel_work,
            context_parallel_collectives=context_parallel_collectives,
        )

    @property
    def recipe_guards(self) -> tuple[JsonObject, ...]:
        return tuple(row.to_dict() for row in self.recipe_guard_entries)

    @property
    def implementation_selections(self) -> tuple[JsonObject, ...]:
        return tuple(row.to_dict() for row in self.implementation_selection_entries)

    def to_dict(self, *, include_ops: bool = True) -> JsonObject:
        payload: JsonObject = {
            "iteration": self.plan.iteration,
            "mode": self.mode,
            "recipe": self.recipe,
            "valid_tokens": self.valid_tokens,
            "padded_tokens": self.padded_tokens,
            "padding_tokens": self.padded_tokens - self.valid_tokens,
            "graph_bucket": slot_wire_value(self.graph_bucket),
            "replay_scope": self.replay_scope,
            "stage_count": self.stage_count,
            "routing": self.routing.value.to_dict() if self.routing.present else JsonNull.NULL,
            "recipe_guards": list(self.recipe_guards),
            "notes": list(self.notes),
            "requests": [project_json(view.to_dict()) for view in self.plan.requests],
            "implementation_selections": list(self.implementation_selections),
        }
        if self.local_tokens:
            payload["local_tokens"] = int(self.local_tokens)
        if self.context_parallel_work.present:
            payload["context_parallel_work"] = project_json(self.context_parallel_work.value)
        if self.context_parallel_collectives:
            payload["context_parallel_collectives"] = project_json(self.context_parallel_collectives)
        if include_ops:
            payload["ops"] = [op.to_dict() for op in self.ops]
        return payload


__all__ = [
    "FIELD_ACTIONS", "KERNEL_BACKENDS", "KERNEL_READINESS_VALUES",
    "L2_ADMISSION_MODES", "LINEAR_METHODS", "OWNER_KINDS",
    "SEMANTIC_REF_KINDS", "SERIAL_PHASE_PIPES", "SERIAL_PHASE_UNITS",
    "STATE_EFFECT_ACTIONS", "WORK_KINDS", "AllocationEffect",
    "FieldDisposition", "IterationWork", "KernelBackend", "KernelBinding",
    "KernelReadiness", "L2AdmissionMode", "LinearMethod", "OpSpec",
    "OwnerKind", "OwnerMemoryResidency", "OwnerScheduleSpec",
    "ProgramFragment", "ResourcePolicy", "RoutingStats",
    "SemanticRef", "SerialPhasePipe", "SerialPhaseSpec", "SerialPhaseUnit",
    "StateEffect", "TensorPrecisionABI", "WorkItem", "WorkSet",
]


_CONTROL_FAMILIES = frozenset({"event", "barrier"})


@dataclass(frozen=True)
class RetainedPort:
    """One named physical output of a contracted region."""
    value_id: str
    port_id: str
    dtype: str
    shape: tuple[int, ...]
    layout: str
    storage_bytes: Slot[int]
    public: bool = False


_PortDeclaration: TypeAlias = OpSpec | OpPortContract
_PortEntries: TypeAlias = tuple[tuple[str, str], ...]
_TypedPortEntries: TypeAlias = tuple[PortBindingRecord, ...]


def rewritten_control_edges(
    edges: tuple[ControlEdgeRecord, ...], replacements: Mapping[str, tuple[str, ...]],
) -> tuple[ControlEdgeRecord, ...]:
    """Redirect typed control predecessors in order, retaining their first source."""
    rewritten: dict[tuple[ControlEdgeKind, str], ControlEdgeRecord] = {}
    for edge in edges:
        predecessor = edge.predecessor.value
        for parent in replacements.get(predecessor, (predecessor,)):
            identity = edge.kind, parent
            if identity in rewritten:
                continue
            rewritten[identity] = edge if parent == predecessor else replace(
                edge, predecessor=NodeId(parent),
                rewritten_from=Slot.of(edge.rewritten_from.value_or(edge.predecessor)),
            )
    return tuple(rewritten.values())


def _port_contract(declaration: _PortDeclaration) -> OpPortContract:
    return declaration.ports if isinstance(declaration, OpSpec) else declaration


def declared_control_order(declaration: _PortDeclaration) -> tuple[str, ...]:
    """Union the control predecessors in first-occurrence order."""
    edges = _port_contract(declaration).control_edges.value_or(())
    return tuple(dict.fromkeys((edge.predecessor.value for edge in edges), False))


def input_port_entries(declaration: _PortDeclaration) -> _PortEntries:
    """All explicit operand occurrences, including positional repeats."""
    bindings = _port_contract(declaration).input_bindings.value_or(())
    return tuple((entry.producer.value, entry.port.value) for entry in bindings)


def declared_control_names(declaration: _PortDeclaration) -> frozenset[str]:
    """Names the operator explicitly declares as scheduling-only controls."""
    return frozenset(declared_control_order(declaration))


EMPTY_OP_INDEX: Mapping[str, OpSpec] = MappingProxyType({})


def is_control_node(node_id: str, ops_by_name: Mapping[str, OpSpec] = EMPTY_OP_INDEX) -> bool:
    """True when ``node_id`` names an event/barrier scheduling node."""
    if str(node_id).startswith(("event:", "barrier:")):
        return True
    node = ops_by_name.get(node_id)
    return (
        node is not None and node.family in _CONTROL_FAMILIES
        and not (node.sharding.sequence_parallel.present and node.ports.materialization == Slot.of("view"))
    )


def control_dependency_names(op: OpSpec, ops_by_name: Mapping[str, OpSpec] = EMPTY_OP_INDEX
                             ) -> frozenset[str]:
    """The one canonical data-vs-control dependency classifier.

    Projection and the positional-port helpers both call this function, so a
    dependency can never be control in one place and a tensor in the other.  A
    dependency is control when the operator declares it as a control edge,
    when it is an explicit ``control:*`` node, or when it names an event/barrier
    node that the operator did not bind as an explicit data port.  A caller may
    therefore still author ``family='event'`` nodes and explicitly bind one as
    data; it is never forbidden and graph validation is not weakened.

    An explicit ``fusion_input_ports`` data binding is authoritative over the
    same name being declared in a control key: contraction may merge a genuine
    data producer of one member with a pure control predecessor of another into
    one fused id, and the surviving data port must not be erased by that merged
    control declaration.  The name stays a scheduling ``deps`` edge either way.
    """
    explicit = {dep for dep, _port in input_port_entries(op)}
    names = set(declared_control_names(op))
    for dep in op.deps:
        dep = str(dep)
        if dep.startswith("control:") or (is_control_node(dep, ops_by_name)
                                          and dep not in explicit):
            names.add(dep)
    return frozenset(names - explicit)


def rewritten_dependencies(op: OpSpec, positions: tuple[tuple[str, str], ...],
                           replacements: Mapping[str, str],
                           ops_by_name: Mapping[str, OpSpec] = EMPTY_OP_INDEX) -> tuple[str, ...]:
    """Rebuild scheduling ``deps`` without promoting or deleting controls.

    ``positions`` is the authoritative positional *data* operand sequence.
    Data dependencies keep their original scheduling order, control
    dependencies are carried through verbatim, and any explicit boundary
    operand absent from ``deps`` is appended so its producer stays ordered
    before the consumer.  Only this scheduling tuple is deduplicated; the
    positional expression remains separate.
    """
    data = [str(dep) for dep, _port in positions]
    controls = control_dependency_names(op, ops_by_name)
    deps = [str(dep) for dep in op.deps]
    ordered = [dep for dep in deps if dep in controls or dep in data]
    ordered.extend(dep for dep in deps if dep not in ordered)
    ordered.extend(dep for dep in data if dep not in ordered)
    return tuple({replacements.get(dep, dep): True for dep in ordered})


def operand_ports(deps: tuple[str, ...], declaration: _PortDeclaration
                  ) -> tuple[tuple[str, str, bool], ...]:
    """Consumed port for every dependency occurrence, in operand order.

    A rewritten operator declares ``(dependency, producer_port)`` pairs in the
    same order as its data dependencies.  When the producer occurs twice, the
    two declared ports are returned in occurrence order; an occurrence without
    a declaration falls back to the producer's primary ``:out`` port.  The
    third field tells the caller whether the port was explicit, so unrelated
    bindings can be preserved without materializing synthetic entries.
    """
    pending: dict[str, list[str]] = {}
    for dep, port in input_port_entries(declaration):
        pending.setdefault(dep, []).append(port)
    counts: dict[str, int] = {}
    for dep in deps:
        counts[dep] = counts.get(dep, 0) + 1
    found = []
    for dep in deps:
        counts[dep] -= 1
        options = pending.get(dep)
        if not options:
            found.append((dep, f"{dep}:out", False))
        elif counts[dep] == 0:
            # The last occurrence of a producer consumes every remaining
            # declared port.  A deduplicated dependency list may therefore
            # still carry two or more distinct boundary tensors.
            found.extend((dep, port, True) for port in options)
            pending[dep] = []
        else:
            found.append((dep, options.pop(0), True))
    return tuple(found)


def full_operand_ports(op: OpSpec, ops_by_name: Mapping[str, OpSpec] = EMPTY_OP_INDEX
                       ) -> tuple[tuple[str, str], ...]:
    """Complete global positional *data* operands of one operator.

    ``OpSpec.deps`` is a scheduling set after a contraction and may be
    deduplicated, but the tensor expression of an operator is an ordered tuple
    in which the same external value or producer may occur several times.  The
    control classification is exactly :func:`control_dependency_names`: declared
    controls, ``control:*`` nodes, and implicit event/barrier nodes that were
    not explicitly bound as data ports are excluded *before* the positional
    sequence is built.  An existing dependency therefore never changes from
    control to data merely because an event rewrite materializes the snapshot.

    The declared ``fusion_input_ports`` list is authoritative when it covers
    every data occurrence implied by ``deps``, including an empty scheduling
    tuple (a prior fusion can expose several ports of one producer). Otherwise every
    data dependency occurrence is materialized in exact index order
    ``0 .. len(data_deps) - 1``, filling that position with its declared port or
    the producer's primary ``:out`` port.  Nothing here mutates the operator.
    """
    deps = tuple(str(dep) for dep in op.deps)
    controls = control_dependency_names(op, ops_by_name)
    data_deps = tuple(dep for dep in deps if dep not in controls)
    implied = operand_ports(data_deps, op)
    explicit = input_port_entries(op)
    if explicit and len(explicit) >= len(implied) \
            and set(data_deps) <= {dep for dep, _port in explicit}:
        # Preserve the complete declared sequence verbatim: it can carry more
        # boundary tensors than deduplicated scheduling producers.
        return explicit
    return tuple((dep, port) for dep, port, _explicit in implied)


@overload
def replace_input_ports(declaration: OpSpec, entries: _PortEntries | _TypedPortEntries) -> OpSpec: ...


@overload
def replace_input_ports(declaration: OpPortContract, entries: _PortEntries | _TypedPortEntries) -> OpPortContract: ...


def replace_input_ports(
    declaration: _PortDeclaration, entries: _PortEntries | _TypedPortEntries,
) -> _PortDeclaration:
    """Replace the ordered operand bindings, including an explicitly empty declaration."""
    if isinstance(declaration, OpSpec):
        return declaration.with_ports(replace_input_ports(declaration.ports, entries))
    records = tuple(
        entry if isinstance(entry, PortBindingRecord) else PortBindingRecord(NodeId(entry[0]), PortName(entry[1]))
        for entry in entries
    )
    return replace(declaration, input_bindings=Slot.of(records))


@overload
def merge_input_ports(declaration: OpSpec, entries: _PortEntries | _TypedPortEntries) -> OpSpec: ...


@overload
def merge_input_ports(declaration: OpPortContract, entries: _PortEntries | _TypedPortEntries) -> OpPortContract: ...


def merge_input_ports(
    declaration: _PortDeclaration, entries: _PortEntries | _TypedPortEntries,
) -> _PortDeclaration:
    """Append producer-port bindings in occurrence order."""
    pairs = tuple(
        (entry.producer.value, entry.port.value) if isinstance(entry, PortBindingRecord) else entry
        for entry in entries
    )
    if not pairs:
        return declaration
    merged = (*input_port_entries(declaration), *pairs)
    if isinstance(declaration, OpSpec):
        return replace_input_ports(declaration, merged)
    return replace_input_ports(declaration, merged)


def event_control_rewrite(
    op: OpSpec, replacements: Mapping[str, str], ops_by_name: Mapping[str, OpSpec] = EMPTY_OP_INDEX,
) -> tuple[tuple[str, ...], OpPortContract]:
    """Rewrite scheduling dependencies while keeping the original tensor operands."""
    deps = tuple(dict.fromkeys((replacements.get(dep, dep) for dep in op.deps), False))
    entries = full_operand_ports(op, ops_by_name)
    def rewrite_edge(edge: ControlEdgeRecord) -> ControlEdgeRecord:
        predecessor = edge.predecessor.value
        target = replacements.get(predecessor, predecessor)
        if target == predecessor:
            return edge
        return ControlEdgeRecord(NodeId(target), edge.kind, Slot.of(edge.predecessor))

    controls = op.ports.control_edges.value_or(())
    already_declared = frozenset(edge.predecessor.value for edge in controls)
    rewritten = tuple(rewrite_edge(edge) for edge in controls) + tuple(
        ControlEdgeRecord(NodeId(replacements[dep]), "event_rewrite", Slot.of(NodeId(dep)))
        for dep in dict.fromkeys(op.deps, False)
        if dep not in already_declared and dep in replacements and replacements[dep] != dep
    )
    return deps, replace(replace_input_ports(op.ports, entries), control_edges=Slot.of(rewritten))


@overload
def restore_input_ports(declaration: OpSpec, origins: Mapping[str, tuple[str, ...]]) -> OpSpec: ...


@overload
def restore_input_ports(declaration: OpPortContract, origins: Mapping[str, tuple[str, ...]]) -> OpPortContract: ...


def restore_input_ports(
    declaration: _PortDeclaration, origins: Mapping[str, tuple[str, ...]],
) -> _PortDeclaration:
    """Restore original producer ids when generated events are stripped."""
    entries = input_port_entries(declaration)
    if not entries or not origins:
        return declaration
    restored = []
    for dep, port in entries:
        origin = origins.get(dep)
        if origin is None:
            restored.append((dep, port))
        elif len(origin) == 1:
            restored.append((origin[0], port))
    rewritten = tuple(restored)
    if rewritten == entries:
        return declaration
    if isinstance(declaration, OpSpec):
        return replace_input_ports(declaration, rewritten)
    return replace_input_ports(declaration, rewritten)


def projected_ports(declaration: _PortDeclaration) -> tuple[RetainedPort, ...]:
    """Project retained tensor outputs to the compatibility view."""
    ports = _port_contract(declaration).retained_ports.value_or(())
    return tuple(
        RetainedPort(
            value_id=port.value_id.value, port_id=port.port_id.value, dtype=port.dtype.value,
            shape=port.shape, layout=port.layout, storage_bytes=port.storage_bytes, public=port.public,
        )
        for port in ports
    )


PCP_GDN_HUPDATE_RECIPE = "pcp_gdn_hupdate"
PCP_GDN_HUPDATE_ABIS = frozenset({
    PCP_GDN_HUPDATE_RECIPE,
    "chunk_gated_delta_rule_fwd_hupdate",
    "chunk_gated_delta_rule_fwd_kernel_hupdate_blockdim64",
})


@dataclass(frozen=True, slots=True)
class _WorkAmount:
    key: str
    amount: float


@dataclass(frozen=True, slots=True)
class _WorkFields:
    matrix_entries: tuple[_WorkAmount, ...]
    resource_entries: tuple[_WorkAmount, ...]


@dataclass(frozen=True, slots=True, init=False)
class Work(_WorkFields):
    """Matrix FLOPs by compute precision; other resources retain physical units."""

    def __init__(
        self, matrix: Mapping[str, float] | None = None, resources: Mapping[str, float] | None = None, *,
        matrix_entries: tuple[_WorkAmount, ...] = (), resource_entries: tuple[_WorkAmount, ...] = (),
    ) -> None:
        if matrix is not None:
            matrix_entries = tuple(_WorkAmount(key, amount) for key, amount in sorted(matrix.items()))
        if resources is not None:
            resource_entries = tuple(_WorkAmount(key, amount) for key, amount in sorted(resources.items()))
        if any(entry.key == "cube" for entry in resource_entries):
            raise ValueError("matrix_work_requires_explicit_precision")
        if any(not math.isfinite(entry.amount) or entry.amount < 0
               for entry in (*matrix_entries, *resource_entries)):
            raise ValueError("physical_work_must_be_finite_and_nonnegative")
        _WorkFields.__init__(self, matrix_entries, resource_entries)

    @property
    def matrix(self) -> Mapping[str, float]:
        return {entry.key: entry.amount for entry in self.matrix_entries}

    @property
    def resources(self) -> Mapping[str, float]:
        return {entry.key: entry.amount for entry in self.resource_entries}

    def __add__(self, other: Work) -> Work:
        def merge(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float]:
            return {k: a.get(k, 0) + b.get(k, 0) for k in a.keys() | b.keys()}
        return Work(merge(self.matrix, other.matrix), merge(self.resources, other.resources))

    def scaled(self, count: float) -> Work:
        return Work({k: v * count for k, v in self.matrix.items()},
                    {k: v * count for k, v in self.resources.items()})

    @classmethod
    def from_op(cls, op: OpSpec, *, default_dtype: str = "") -> Work:
        """Extract canonical typed work from an untouched ``OpSpec`` declaration."""
        abi = op.precision_abi
        resolved_dtype = (
            (abi.value.compute_dtype if abi.present else "")
            or str(op.dtype or "")
            or str(default_dtype or "")
        )
        matrix: dict[str, float] = {}
        for dtype, amount in op.matrix_flops or ():
            val = float(amount)
            if val:
                matrix[str(dtype)] = matrix.get(str(dtype), 0.0) + val
        if not matrix:
            total_flops = float(op.flops or 0.0)
            if total_flops:
                matrix[resolved_dtype] = total_flops
        resources: dict[str, float] = {}
        for amount, role in (
            (op.hbm_bytes, "hbm"), (op.mte2_bytes, "mte2"), (op.mte3_bytes, "mte3"),
            (op.vector_ops, "vector"), (op.link_bytes, "link"),
        ):
            value = float(amount or 0.0)
            if value:
                resources[role] = resources.get(role, 0.0) + value
        terms = op.execution.lowering.resource_work.value_or(ResourceWorkTerms())
        if not matrix:
            matrix.update(terms.aic_flops)
        for role, amount in (
            ("hbm", terms.total_hbm_bytes), ("mte2_aic", terms.mte2_aic_bytes),
            ("mte2_aiv", terms.mte2_aiv_bytes), ("mte3", terms.mte3_bytes),
            ("vector", terms.total_aiv_ops), ("link", terms.hccl_bytes),
        ):
            if amount and role not in resources and not (role.startswith("mte2_") and "mte2" in resources):
                resources[role] = amount
        for role, amount in (
            ("mte1", op.execution.memory.mte1_bytes.value_or(0.0) + terms.mte1_bytes),
            ("fixpipe", op.quant.fixpipe_bytes.value_or(0.0) + terms.fixpipe_bytes),
            ("l2", terms.l2_bytes), ("aicpu", terms.aicpu_ms),
        ):
            if amount:
                resources[role] = amount
        for term in terms.extended:
            if term.amount:
                resources[term.pipe] = resources.get(term.pipe, 0.0) + term.amount
        return cls(matrix, resources)

    def apply(self, op: OpSpec) -> OpSpec:
        resources = dict(self.resources)
        hbm = resources.pop("hbm", 0.0)
        mte2 = resources.pop("mte2", 0.0)
        mte3 = resources.pop("mte3", 0.0)
        vector = resources.pop("vector", 0.0)
        link = resources.pop("link", 0.0)
        declared = op.execution.lowering.resource_work.value_or(ResourceWorkTerms())
        extended = tuple(
            replace(term, amount=resources.pop(term.pipe)) for term in declared.extended
            if term.pipe in resources
        )
        terms = ResourceWorkTerms(
            mte1_bytes=resources.pop("mte1", 0.0),
            mte2_aic_bytes=resources.pop("mte2_aic", 0.0),
            mte2_aiv_bytes=resources.pop("mte2_aiv", 0.0),
            fixpipe_bytes=resources.pop("fixpipe", 0.0),
            l2_bytes=resources.pop("l2", 0.0),
            aicpu_ms=resources.pop("aicpu", 0.0),
            extended=extended,
        )
        if any(resources.values()):
            raise ModelingError(f"unsupported_operator_work_roles:{','.join(sorted(resources))}")
        execution = replace(
            op.execution,
            memory=replace(op.execution.memory, mte1_bytes=EMPTY_SLOT),
            lowering=replace(op.execution.lowering, resource_work=Slot.of(terms) if terms != ResourceWorkTerms() else EMPTY_SLOT),
        )
        total_flops = sum(v for v in self.matrix.values() if v)
        matrix_items = tuple(sorted((k, v) for k, v in self.matrix.items() if k and v))
        return replace(
            op, hbm_bytes=hbm, mte2_bytes=mte2, mte3_bytes=mte3, vector_ops=vector,
            link_bytes=link, flops=total_flops, matrix_flops_typed=dtype_flop_entries(matrix_items),
            execution=execution, quant=replace(op.quant, fixpipe_bytes=EMPTY_SLOT),
        )
