# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit-bearing work, semantic effects, precision/kernel contracts, and fragments.

[Role]
  Define immutable precision/kernel/owner-schedule records, work records,
  semantic/state/field effects, and the common program-fragment contract used
  by workload lowering and downstream model/framework/native adapters.

[Invariants]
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
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, TypedDict, TypeVar

from mindie_agent.sim.ir.cache_abi import StateEffect as StateEffect
from mindie_agent.sim.ir.domain_types import NodeId
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_WEIGHT_QUANT_CONTRACT,
    ControlEdgeKind,
    ControlEdgeRecord,
    WeightQuantContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    EMPTY_FRAGMENT_SEMANTICS,
    FragmentSemantics,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, Slot

from .common import ModelingError
from .datapath import SourceRef
from .invocation import Occurrence
from .json_wire import WireEncoder, encode_json, project_json
from .subgraphs import PortSet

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


_EMPTY_WORK_SET = WorkSet()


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
        work: WorkSet = _EMPTY_WORK_SET,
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


__all__ = [
    "FIELD_ACTIONS", "KERNEL_BACKENDS", "KERNEL_READINESS_VALUES",
    "L2_ADMISSION_MODES", "LINEAR_METHODS", "OWNER_KINDS",
    "SEMANTIC_REF_KINDS", "SERIAL_PHASE_PIPES", "SERIAL_PHASE_UNITS",
    "STATE_EFFECT_ACTIONS", "WORK_KINDS", "AllocationEffect",
    "FieldDisposition", "KernelBackend", "KernelBinding",
    "KernelReadiness", "L2AdmissionMode", "LinearMethod",
    "OwnerKind", "OwnerMemoryResidency", "OwnerScheduleSpec",
    "PCP_GDN_HUPDATE_ABIS", "PCP_GDN_HUPDATE_RECIPE",
    "ProgramFragment", "ResourcePolicy",
    "SemanticRef", "SerialPhasePipe", "SerialPhaseSpec", "SerialPhaseUnit",
    "StateEffect", "TensorPrecisionABI", "Work", "WorkItem", "WorkSet",
    "operator_choice", "rewritten_control_edges",
]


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
