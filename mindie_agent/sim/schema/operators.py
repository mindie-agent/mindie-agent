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
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from .common import ModelingError
from .datapath import SourceRef
from .invocation import Occurrence
from .subgraphs import PortSet
from .workload import IterationPlan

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
LINEAR_METHODS = frozenset({"dense", "w8a8", "w4a8", "w4a16", "w8a16", "w4a4_laos", "fp8", "mx_fp8", "mx_fp4", "none"})

ActivationQuantMode = Literal["none", "static_per_tensor", "dynamic_per_token", "dynamic_mx32", "pd_mixed"]

KernelReadiness = Literal["shipping", "proposed_pr", "synthesized_target", "tiler_extension"]
KERNEL_READINESS_VALUES = frozenset({
    "shipping", "proposed_pr", "synthesized_target", "tiler_extension",
})

KernelBackend = Literal[
    "CANN", "HCCL/MC2", "Triton", "TileLang", "AscendC", "Catlass",
    "PyTorch-NPU", "Custom-Ops", "Host", "Logical",
]
KERNEL_BACKENDS = frozenset({
    "CANN", "HCCL/MC2", "Triton", "TileLang", "AscendC", "Catlass",
    "PyTorch-NPU", "Custom-Ops", "Host", "Logical",
})

SerialPhasePipe = Literal[
    "cube", "vec_alu", "vec_sfu", "vec_reduce", "cast",
    "mte1", "mte2", "mte3", "fixpipe", "ub_copy", "link",
]
SERIAL_PHASE_PIPES = frozenset({
    "cube", "vec_alu", "vec_sfu", "vec_reduce", "cast",
    "mte1", "mte2", "mte3", "fixpipe", "ub_copy", "link",
})

SerialPhaseUnit = Literal["flop", "op", "bytes", "groups"]
SERIAL_PHASE_UNITS = frozenset({"flop", "op", "bytes", "groups"})

L2AdmissionMode = Literal["stream", "reuse", "bypass"]
L2_ADMISSION_MODES = frozenset({"stream", "reuse", "bypass"})

OwnerKind = Literal["aic", "aiv", "mix", "hccl", "host"]
OWNER_KINDS = frozenset({"aic", "aiv", "mix", "hccl", "host"})


def _nonneg_int(value: Any, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _nonneg_finite(value: Any, code: str) -> float:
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
class TensorPrecisionABI:
    """Exact per-port execution precision, scaling, and layout ABI."""

    linear_method: LinearMethod
    input_dtype: str
    weight_dtype: str = ""
    output_dtype: str = ""
    compute_dtype: str = ""
    accum_dtype: str = "fp32"
    weight_layout: str = "ND"
    weight_block: tuple[int, ...] = ()
    weight_scale_dtype: str = ""
    weight_scale_bytes: int = 0
    weight_metadata: tuple[tuple[str, Any], ...] = ()
    act_group_size: int = 0
    act_scale_dtype: str = ""
    act_scale_pack: str = ""
    explicit_cast_on_entry: str = ""
    explicit_cast_on_exit: str = ""
    activation_quant_mode: ActivationQuantMode = "none"
    weight_offset_dtype: str = ""

    def __post_init__(self) -> None:
        if self.activation_quant_mode not in {"none", "static_per_tensor", "dynamic_per_token", "dynamic_mx32", "pd_mixed"}:
            raise ModelingError(f"tensor_precision_abi_quant_mode_invalid:{self.activation_quant_mode}")
        if self.linear_method not in LINEAR_METHODS:
            raise ModelingError(f"tensor_precision_abi_method_invalid:{self.linear_method!r}")
        if not isinstance(self.input_dtype, str) or not self.input_dtype.strip():
            raise ModelingError("tensor_precision_abi_input_dtype_required")
        for attr in (
            "weight_dtype", "output_dtype", "compute_dtype", "accum_dtype",
            "weight_layout", "weight_scale_dtype", "act_scale_dtype",
            "act_scale_pack", "explicit_cast_on_entry", "explicit_cast_on_exit", "weight_offset_dtype",
        ):
            if not isinstance(getattr(self, attr), str):
                raise ModelingError(f"tensor_precision_abi_field_invalid:{attr}")
        block = tuple(self.weight_block)
        if any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 1 for dim in block):
            raise ModelingError(f"tensor_precision_abi_weight_block_invalid:{block!r}")
        object.__setattr__(self, "input_dtype", self.input_dtype.strip().lower())
        object.__setattr__(self, "weight_block", block)
        object.__setattr__(
            self,
            "weight_scale_bytes",
            _nonneg_int(self.weight_scale_bytes, "tensor_precision_abi_scale_bytes_invalid"),
        )
        object.__setattr__(
            self,
            "act_group_size",
            _nonneg_int(self.act_group_size, "tensor_precision_abi_act_group_invalid"),
        )
        raw_meta = self.weight_metadata
        if isinstance(raw_meta, Mapping):
            raw_meta = tuple(sorted(raw_meta.items()))
        frozen_meta = tuple(
            (str(k), _frozen_attr(v, f"tensor_precision_abi_meta_invalid:{k}"))
            for k, v in raw_meta
        )
        object.__setattr__(self, "weight_metadata", frozen_meta)

    @property
    def abi_signature(self) -> str:
        """Deterministic SHA-256 signature governing fusion and rewrite legality."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def is_fusion_compatible(self, other: "TensorPrecisionABI") -> bool:
        """Return True iff two ports can merge without an undeclared precision cast."""
        return isinstance(other, TensorPrecisionABI) and self.abi_signature == other.abi_signature

    def to_dict(self) -> dict[str, Any]:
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
            "weight_metadata": dict(self.weight_metadata),
            "activation_quant_mode": self.activation_quant_mode,
            "weight_offset_dtype": self.weight_offset_dtype,
            "act_group_size": self.act_group_size,
            "act_scale_dtype": self.act_scale_dtype,
            "act_scale_pack": self.act_scale_pack,
            "explicit_cast_on_entry": self.explicit_cast_on_entry,
            "explicit_cast_on_exit": self.explicit_cast_on_exit,
        }


_RETIRED_LEGACY_DSL_TOKEN = "cann" + "bot"


@dataclass(frozen=True, slots=True)
class KernelBinding:
    """Architecture-verified kernel identity bound at executable operator birth."""

    kernel_id: str
    backend: KernelBackend
    arch_family: str
    submodule: str = ""
    macro_module: str = ""
    readiness: KernelReadiness = field(kw_only=True)
    source_ref: SourceRef | None = None
    recipe_id: str = ""
    template_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str):
            raise ModelingError("kernel_binding_backend_invalid")
        if _RETIRED_LEGACY_DSL_TOKEN in self.backend.lower():
            raise ModelingError(f"kernel_binding_banned_backend:{self.backend!r}")
        if self.backend not in KERNEL_BACKENDS:
            raise ModelingError(f"kernel_binding_backend_unknown:{self.backend!r}")
        if not isinstance(self.kernel_id, str):
            raise ModelingError("kernel_binding_kernel_id_invalid")
        if _RETIRED_LEGACY_DSL_TOKEN in self.kernel_id.lower():
            raise ModelingError(f"kernel_binding_banned_kernel_id:{self.kernel_id!r}")
        if self.backend != "Logical" and not self.kernel_id.strip():
            raise ModelingError("kernel_binding_kernel_id_required")
        if not isinstance(self.arch_family, str) or not self.arch_family.strip():
            raise ModelingError("kernel_binding_arch_family_required")
        if self.readiness not in KERNEL_READINESS_VALUES:
            raise ModelingError(f"kernel_binding_readiness_invalid:{self.readiness!r}")
        if self.source_ref is not None and not isinstance(self.source_ref, SourceRef):
            raise ModelingError("kernel_binding_source_ref_invalid")
        for attr in ("submodule", "macro_module", "recipe_id", "template_id"):
            if not isinstance(getattr(self, attr), str):
                raise ModelingError(f"kernel_binding_field_invalid:{attr}")
        object.__setattr__(self, "kernel_id", self.kernel_id.strip())
        object.__setattr__(self, "arch_family", self.arch_family.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_id": self.kernel_id,
            "backend": self.backend,
            "arch_family": self.arch_family,
            "submodule": self.submodule,
            "macro_module": self.macro_module,
            "readiness": self.readiness,
            "source_ref": self.source_ref.to_dict() if self.source_ref is not None else None,
            "recipe_id": self.recipe_id,
            "template_id": self.template_id,
        }


@dataclass(frozen=True, slots=True)
class SerialPhaseSpec:
    """One causally ordered execution phase inside the busiest hardware owner."""

    name: str
    pipe: SerialPhasePipe
    owner_work: float
    unit: SerialPhaseUnit
    dependent_chain_steps: int = 0
    overlap_with: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelingError("serial_phase_name_required")
        if self.pipe not in SERIAL_PHASE_PIPES:
            raise ModelingError(f"serial_phase_pipe_invalid:{self.pipe!r}")
        if self.unit not in SERIAL_PHASE_UNITS:
            raise ModelingError(f"serial_phase_unit_invalid:{self.unit!r}")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "owner_work", _nonneg_finite(self.owner_work, "serial_phase_work_invalid"))
        object.__setattr__(
            self,
            "dependent_chain_steps",
            _nonneg_int(self.dependent_chain_steps, "serial_phase_chain_steps_invalid"),
        )
        overlaps = tuple(self.overlap_with)
        if not all(isinstance(item, str) and item.strip() for item in overlaps):
            raise ModelingError("serial_phase_overlap_with_invalid")
        object.__setattr__(self, "overlap_with", overlaps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pipe": self.pipe,
            "owner_work": self.owner_work,
            "unit": self.unit,
            "dependent_chain_steps": self.dependent_chain_steps,
            "overlap_with": list(self.overlap_with),
        }


@dataclass(frozen=True, slots=True)
class OwnerMemoryResidency:
    """Distinguishes on-chip UB residency, owner-local DMA traffic, and shared HBM traffic."""

    ub_live_bytes: int
    ub_capacity_bytes: int
    spill_reload_passes: int = 1
    owner_mte2_bytes: float = 0.0
    owner_mte3_bytes: float = 0.0
    shared_hbm_read_bytes: float = 0.0
    shared_hbm_write_bytes: float = 0.0
    l2_admission_mode: L2AdmissionMode = "reuse"

    def __post_init__(self) -> None:
        ub_live = _nonneg_int(self.ub_live_bytes, "owner_residency_ub_live_invalid")
        ub_cap = _nonneg_int(self.ub_capacity_bytes, "owner_residency_ub_capacity_invalid")
        if ub_cap > 0 and ub_live > ub_cap:
            raise ModelingError(
                f"owner_residency_ub_overflow:ub_live_bytes={ub_live}>ub_capacity_bytes={ub_cap}"
            )
        if self.l2_admission_mode not in L2_ADMISSION_MODES:
            raise ModelingError(f"owner_residency_l2_mode_invalid:{self.l2_admission_mode!r}")
        object.__setattr__(self, "ub_live_bytes", ub_live)
        object.__setattr__(self, "ub_capacity_bytes", ub_cap)
        object.__setattr__(
            self,
            "spill_reload_passes",
            _nonneg_int(self.spill_reload_passes, "owner_residency_spill_passes_invalid"),
        )
        for attr in (
            "owner_mte2_bytes", "owner_mte3_bytes",
            "shared_hbm_read_bytes", "shared_hbm_write_bytes",
        ):
            object.__setattr__(
                self, attr, _nonneg_finite(getattr(self, attr), f"owner_residency_{attr}_invalid")
            )

    def to_dict(self) -> dict[str, Any]:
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


@dataclass(frozen=True, slots=True)
class OwnerScheduleSpec:
    """Tiler-emitted physical owner schedule preserved through Engine and Rewrite."""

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

    def __post_init__(self) -> None:
        if self.owner_kind not in OWNER_KINDS:
            raise ModelingError(f"owner_schedule_kind_invalid:{self.owner_kind!r}")
        if not isinstance(self.tiling_strategy, str) or not self.tiling_strategy.strip():
            raise ModelingError("owner_schedule_tiling_strategy_required")
        if not isinstance(self.parallel_axis, str) or not self.parallel_axis.strip():
            raise ModelingError("owner_schedule_parallel_axis_required")
        work_tiles = _nonneg_int(self.work_tiles, "owner_schedule_work_tiles_invalid")
        launched = _nonneg_int(self.launched_owners, "owner_schedule_launched_owners_invalid")
        active = _nonneg_int(self.active_owners, "owner_schedule_active_owners_invalid")
        total = _nonneg_int(self.total_owners, "owner_schedule_total_owners_invalid")
        max_tiles = _nonneg_int(self.max_tiles_per_owner, "owner_schedule_max_tiles_invalid")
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
        if not isinstance(self.residency, OwnerMemoryResidency):
            raise ModelingError("owner_schedule_residency_invalid")
        phases = tuple(self.serial_phases)
        if not all(isinstance(phase, SerialPhaseSpec) for phase in phases):
            raise ModelingError("owner_schedule_serial_phases_invalid")
        if not isinstance(self.dispatch_envelope_source, str):
            raise ModelingError("owner_schedule_dispatch_source_invalid")
        object.__setattr__(self, "tiling_strategy", self.tiling_strategy.strip())
        object.__setattr__(self, "parallel_axis", self.parallel_axis.strip())
        object.__setattr__(self, "work_tiles", work_tiles)
        object.__setattr__(self, "launched_owners", launched)
        object.__setattr__(self, "active_owners", active)
        object.__setattr__(self, "total_owners", total)
        object.__setattr__(self, "max_tiles_per_owner", max_tiles)
        object.__setattr__(self, "serial_phases", phases)

    def to_dict(self) -> dict[str, Any]:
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


def _frozen_attr(value: Any, reason: str) -> Any:
    """Freeze an attribute value without silently losing mapping entries."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return tuple(sorted((str(key), _frozen_attr(item, reason))
                            for key, item in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_frozen_attr(item, reason) for item in value)
    raise ModelingError(f"{reason}:unsupported_value_type:{type(value).__name__}")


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

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "role": self.role}

    @property
    def key(self) -> tuple[str, str, str]:
        return self.kind, self.name, self.role


@dataclass(frozen=True)
class SemanticAttr:
    """One named semantic attribute with its unit and provenance."""

    name: str
    value: Any
    unit: str = ""
    source: str = "declared"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelingError("semantic_attr_name_invalid")
        if not isinstance(self.unit, str) or not isinstance(self.source, str):
            raise ModelingError(f"semantic_attr_metadata_invalid:{self.name}")
        object.__setattr__(self, "value", _frozen_attr(
            self.value, f"semantic_attr_value_invalid:{self.name}"))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "value": self.value, "unit": self.unit,
                "source": self.source}


@dataclass(frozen=True)
class StateEffect:
    """A declared state read/write/commit/rollback, not a device operation."""

    target: str
    action: str
    version: int | None = None
    condition: str = ""
    arbiter: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.target, str) or not self.target.strip():
            raise ModelingError(f"state_effect_target_invalid:{self.target}")
        if self.action not in STATE_EFFECT_ACTIONS:
            raise ModelingError(f"state_effect_action_unknown:{self.action}")
        if self.version is not None and (
                not isinstance(self.version, int) or isinstance(self.version, bool)
                or self.version < 0):
            raise ModelingError(f"state_effect_version_invalid:{self.target}")
        if self.action in {"commit", "rollback"} and self.version is None:
            raise ModelingError(f"state_effect_commit_version_required:{self.target}")
        if not isinstance(self.condition, str) or not isinstance(self.arbiter, str):
            raise ModelingError(f"state_effect_policy_invalid:{self.target}")

    def to_dict(self) -> dict[str, Any]:
        return {"target": self.target, "action": self.action,
                "version": self.version, "condition": self.condition,
                "arbiter": self.arbiter}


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

    def to_dict(self) -> dict[str, Any]:
        return {"field": self.field, "action": self.action,
                "source": self.source, "detail": self.detail}


@dataclass(frozen=True)
class WorkItem:
    """One resource demand with an explicit unit and work class."""

    resource: str
    amount: float
    unit: str
    kind: str = "issued"
    source: str = "derived"

    def __post_init__(self) -> None:
        if not isinstance(self.resource, str) or not self.resource.strip():
            raise ModelingError("work_item_resource_invalid")
        if isinstance(self.amount, bool):
            raise ModelingError(f"work_item_amount_invalid:{self.resource}")
        try:
            amount = float(self.amount)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelingError(f"work_item_amount_invalid:{self.resource}") from exc
        if not math.isfinite(amount) or amount < 0:
            raise ModelingError(f"work_item_amount_invalid:{self.resource}")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ModelingError(f"work_item_unit_invalid:{self.resource}")
        if self.kind not in WORK_KINDS:
            raise ModelingError(f"work_item_kind_unknown:{self.kind}")
        if not isinstance(self.source, str):
            raise ModelingError(f"work_item_source_invalid:{self.resource}")
        object.__setattr__(self, "amount", amount)

    def to_dict(self) -> dict[str, Any]:
        return {"resource": self.resource, "amount": self.amount,
                "unit": self.unit, "kind": self.kind, "source": self.source}


@dataclass(frozen=True)
class WorkSet:
    """A finite set of useful and issued work.

    At most one item of each ``(resource, kind)`` pair is allowed.  A resource
    keeps one native unit across useful/issued declarations.  ``service_work``
    returns only issued work, so declaring desirable work never silently adds
    device service.
    """

    items: tuple[WorkItem, ...] = ()

    def __post_init__(self) -> None:
        items = tuple(self.items)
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
        object.__setattr__(self, "items", items)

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

    def to_dict(self) -> dict[str, Any]:
        return {"items": [item.to_dict() for item in self.items],
                "service_work": self.service_work(),
                "useful_work": self.by_resource("useful")}


@dataclass(frozen=True)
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

    def engine_kwargs(self) -> dict[str, object]:
        return {"policy": self.sharing}

    def to_dict(self) -> dict[str, object]:
        return {"sharing": self.sharing, "priority": self.priority,
                "preemptive": self.preemptive}


@dataclass(frozen=True)
class AllocationEffect:
    """One declared acquire/release of a pooled buffer or non-preemptive slot.

    A slot is a pool with ``size=1`` and unit capacity; a stage that acquires
    it keeps it until that stage completes (including declared latency), so
    waiting does not invent extra work.  ``lifetime`` names the boundary that
    owns the release.  ``prediction.program.stage_from_fragment`` converts the
    record to the existing Engine ``Allocation``.
    """

    action: str
    name: str
    pool: str
    size: float
    units: tuple[int, ...] = (0,)
    unit: str = "bytes"
    lifetime: str = "stage"
    condition: str = ""

    def __post_init__(self) -> None:
        if self.action not in {"acquire", "release"}:
            raise ModelingError(f"allocation_effect_action_unknown:{self.action}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelingError("allocation_effect_name_invalid")
        if not isinstance(self.pool, str) or not self.pool.strip():
            raise ModelingError(f"allocation_effect_pool_invalid:{self.name}")
        if isinstance(self.size, bool):
            raise ModelingError(f"allocation_effect_size_invalid:{self.name}")
        try:
            size = float(self.size)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelingError(f"allocation_effect_size_invalid:{self.name}") from exc
        if not math.isfinite(size) or size < 0:
            raise ModelingError(f"allocation_effect_size_invalid:{self.name}")
        units = tuple(self.units)
        if (not units or len(set(units)) != len(units)
                or any(not isinstance(unit, int) or isinstance(unit, bool)
                       or unit < 0 for unit in units)):
            raise ModelingError(f"allocation_effect_units_invalid:{self.name}")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ModelingError(f"allocation_effect_unit_invalid:{self.name}")
        if self.lifetime not in {"stage", "slot", "program", "event"}:
            raise ModelingError(f"allocation_effect_lifetime_unknown:{self.lifetime}")
        if not isinstance(self.condition, str):
            raise ModelingError(f"allocation_effect_condition_invalid:{self.name}")
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "units", units)

    @classmethod
    def acquire(cls, name: str, pool: str, size: float,
                units: tuple[int, ...] = (0,), *, unit: str = "bytes",
                lifetime: str = "stage",
                condition: str = "") -> "AllocationEffect":
        return cls("acquire", name, pool, size, tuple(units), unit, lifetime,
                   condition)

    @classmethod
    def release(cls, name: str, pool: str, size: float,
                units: tuple[int, ...] = (0,), *, unit: str = "bytes",
                lifetime: str = "stage",
                condition: str = "") -> "AllocationEffect":
        return cls("release", name, pool, size, tuple(units), unit, lifetime,
                   condition)

    def to_dict(self) -> dict[str, object]:
        return {"action": self.action, "name": self.name, "pool": self.pool,
                "size": self.size, "units": list(self.units), "unit": self.unit,
                "lifetime": self.lifetime, "condition": self.condition}


@dataclass(frozen=True)
class ProgramFragment:
    """Common declarative fragment consumed by model/framework/native adapters.

    It is a contract, not an executor: typed tensor/state/event ports,
    occurrence identity, nullable semantic references, attrs, unit-bearing
    work, state/field effects and allocation effects.  The existing
    ``prediction.program.stage_from_fragment`` lowers its finite work and
    stage-scoped allocations onto ``Stage``; execution stays on the existing
    ``KernelProgram``/``Engine`` path.
    """

    name: str
    occurrence: Occurrence | None = None
    semantic_refs: tuple[SemanticRef, ...] | None = None
    attrs: tuple[SemanticAttr, ...] = ()
    ports: PortSet = field(default_factory=PortSet)
    work: WorkSet = field(default_factory=WorkSet)
    policies: tuple[tuple[str, ResourcePolicy], ...] = ()
    state_effects: tuple[StateEffect, ...] = ()
    field_effects: tuple[FieldDisposition, ...] = ()
    allocations: tuple[AllocationEffect, ...] = ()
    #: All issued resources in this fragment progress as one coupled flow.
    coupled: bool = False
    repeats: int = 1
    priority: int = 0
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelingError("program_fragment_name_invalid")
        if self.occurrence is not None and not isinstance(self.occurrence, Occurrence):
            raise ModelingError("program_fragment_occurrence_invalid")
        refs = () if self.semantic_refs is None else tuple(self.semantic_refs)
        if not all(isinstance(ref, SemanticRef) for ref in refs):
            raise ModelingError("program_fragment_semantic_refs_invalid")
        object.__setattr__(self, "semantic_refs", refs)
        attrs = tuple(self.attrs)
        if not all(isinstance(attr, SemanticAttr) for attr in attrs):
            raise ModelingError("program_fragment_attrs_invalid")
        if len({attr.name for attr in attrs}) != len(attrs):
            raise ModelingError("program_fragment_attr_duplicate")
        object.__setattr__(self, "attrs", attrs)
        ports = self.ports
        if not isinstance(ports, PortSet):
            raise ModelingError("program_fragment_ports_invalid")
        if not isinstance(self.work, WorkSet):
            raise ModelingError("program_fragment_work_invalid")
        policies = self.policies
        if isinstance(policies, Mapping):
            policies = tuple(policies.items())
        policies = tuple((str(resource), policy) for resource, policy in policies)
        seen: set[str] = set()
        for resource, policy in policies:
            if resource in seen or not isinstance(policy, ResourcePolicy):
                raise ModelingError(f"program_fragment_policy_invalid:{resource}")
            if resource not in self.work.by_resource("issued"):
                raise ModelingError(
                    f"program_fragment_policy_resource_unused:{resource}")
            seen.add(resource)
        object.__setattr__(self, "policies", policies)
        effects = tuple(self.state_effects)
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
        object.__setattr__(self, "state_effects", effects)
        fields = tuple(self.field_effects)
        if not all(isinstance(effect, FieldDisposition) for effect in fields):
            raise ModelingError("program_fragment_field_effects_invalid")
        if len({effect.field for effect in fields}) != len(fields):
            raise ModelingError("program_fragment_field_effect_duplicate")
        object.__setattr__(self, "field_effects", fields)
        allocations = tuple(self.allocations)
        if not all(isinstance(effect, AllocationEffect) for effect in allocations):
            raise ModelingError("program_fragment_allocations_invalid")
        names = [effect.name for effect in allocations if effect.action == "acquire"]
        releases = [effect.name for effect in allocations if effect.action == "release"]
        if len(set(names)) != len(names) or len(set(releases)) != len(releases):
            raise ModelingError("program_fragment_allocation_duplicate")
        object.__setattr__(self, "allocations", allocations)
        if not isinstance(self.coupled, bool):
            raise ModelingError("program_fragment_coupled_invalid")
        if not isinstance(self.repeats, int) or isinstance(self.repeats, bool) \
                or self.repeats < 1:
            raise ModelingError("program_fragment_repeats_invalid")
        if not isinstance(self.priority, int) or isinstance(self.priority, bool) \
                or self.priority < 0:
            raise ModelingError("program_fragment_priority_invalid")
        notes = tuple(self.notes)
        if not all(isinstance(note, str) for note in notes):
            raise ModelingError("program_fragment_notes_invalid")
        object.__setattr__(self, "notes", notes)

    @property
    def service_work(self) -> dict[str, float]:
        """Issued work in Engine units; useful-only declarations are free."""
        return self.work.service_work()

    @property
    def stage_projection_blockers(self) -> tuple[str, ...]:
        """Semantics a single static ``Stage`` cannot execute or represent.

        ``prediction.program.stage_from_fragment`` must raise when this tuple
        is non-empty.  A caller that needs repeats, conditional/program-scoped
        allocations, state/field effects, resource policy, semantic attrs or
        event-port binding consumes the complete ``ProgramFragment`` (also
        retained on ``Stage.fragment``) instead of a lossy projection.
        ``priority`` is not a blocker: ``Stage.prepare`` forwards it to the
        existing Engine's ready heap.
        """
        blockers: list[str] = []
        if self.repeats != 1:
            blockers.append("repeats")
        if self.attrs:
            blockers.append("attrs")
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
        return tuple(dict.fromkeys(blockers))

    @property
    def supports_stage_projection(self) -> bool:
        """True only when one static Stage can carry every declared semantic."""
        return not self.stage_projection_blockers

    def policy(self, resource: str) -> ResourcePolicy:
        for name, policy in self.policies:
            if name == resource:
                return policy
        return ResourcePolicy()

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "occurrence": self.occurrence.to_dict() if self.occurrence else None,
            "semantic_refs": [ref.to_dict() for ref in self.semantic_refs],
            "attrs": [attr.to_dict() for attr in self.attrs],
            "ports": self.ports.to_dict(), "work": self.work.to_dict(),
            "policies": {resource: policy.to_dict()
                         for resource, policy in self.policies},
            "state_effects": [effect.to_dict() for effect in self.state_effects],
            "field_effects": [effect.to_dict() for effect in self.field_effects],
            "allocations": [effect.to_dict() for effect in self.allocations],
            "coupled": self.coupled,
            "repeats": self.repeats, "priority": self.priority,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class OpSpec:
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
    flops: float | None = None
    hbm_bytes: float = 0.0
    mte2_bytes: float = 0.0
    mte3_bytes: float = 0.0
    vector_ops: float = 0.0
    link_bytes: float = 0.0
    link_scope: str = "d2d"
    deps: tuple[str, ...] = ()
    recipe: str = ""
    coverage: str = "decomposed"
    metadata: tuple[tuple[str, Any], ...] = ()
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
    #: Fused matrix work uses separate precision rates on one physical resource.
    #: Empty retains the single-dtype work declaration.
    matrix_flops: tuple[tuple[str, float], ...] = ()
    #: A source call expands into kernels before pricing and host submission.
    #: Both source boundaries require an exact planner; empty is semantic work.
    source_boundary: Literal["", "kernel", "call"] = ""
    #: Optional logical port precision requirements prior to executable birth.
    logical_precision_reqs: tuple[tuple[str, str], ...] = ()
    #: Executable birth bindings populated once hardware/tiler lowering resolves.
    precision_abi: TensorPrecisionABI | None = None
    kernel_binding: KernelBinding | None = None
    owner_schedule: OwnerScheduleSpec | None = None

    def __post_init__(self) -> None:
        # A single precision uses the scalar work count, including after a
        # sharding pass replaces just flops. Mixed work needs an explicit split.
        portions: dict[str, float] = {}
        for dtype, amount in self.matrix_flops:
            portions[dtype] = portions.get(dtype, 0) + _nonneg_finite(amount, "matrix_flops_invalid")
        declared = sum(portions.values())
        total = declared if self.flops is None else _nonneg_finite(self.flops, "matrix_flops_invalid")
        if not portions:
            dtype = (self.precision_abi.compute_dtype if self.precision_abi else "") or self.dtype
            if total and dtype:
                portions[dtype] = total
        elif len(self.matrix_flops) == 1:
            portions[next(iter(portions))] = total
        elif not math.isclose(declared, total):
            raise ModelingError(f"matrix_flops_total_mismatch:{self.op_id}")
        else:
            total = declared
        object.__setattr__(self, "flops", total)
        object.__setattr__(self, "matrix_flops", tuple(sorted((k, v) for k, v in portions.items() if v)))

    @property
    def plan_required(self) -> bool:
        return bool(self.source_boundary)

    @property
    def is_executable_bound(self) -> bool:
        return self.precision_abi is not None and self.kernel_binding is not None

    def require_executable_binding(self) -> tuple[TensorPrecisionABI, KernelBinding]:
        """Assert non-empty executable birth bindings (precision ABI + kernel binding)."""
        if self.precision_abi is None:
            raise ModelingError(f"op_missing_precision_abi:{self.op_id}")
        if self.kernel_binding is None:
            raise ModelingError(f"op_missing_kernel_binding:{self.op_id}")
        return self.precision_abi, self.kernel_binding

    def to_dict(self, *, include_work: bool = True) -> dict[str, Any]:
        payload = {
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
            "metadata": dict(self.metadata),
        }
        if self.returns:
            payload["returns"] = list(self.returns)
        if self.plan_required:
            payload["source_boundary"] = self.source_boundary
        if self.stream:
            payload["stream"] = self.stream
        if self.logical_precision_reqs:
            payload["logical_precision_reqs"] = dict(self.logical_precision_reqs)
        if self.precision_abi is not None:
            payload["precision_abi"] = self.precision_abi.to_dict()
        if self.kernel_binding is not None:
            payload["kernel_binding"] = self.kernel_binding.to_dict()
        if self.owner_schedule is not None:
            payload["owner_schedule"] = self.owner_schedule.to_dict()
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
    expected_padded_rows: float | None = None
    expected_padded_rows_status: str = "unknown"
    #: Global expert ids of the rank whose counts are reported, in local order.
    local_expert_ids: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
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


@dataclass(frozen=True)
class IterationWork:
    ops: tuple[OpSpec, ...]
    plan: IterationPlan
    stage_count: int
    valid_tokens: int
    padded_tokens: int
    graph_bucket: int | None
    mode: str
    recipe: str
    routing: RoutingStats | None = None
    recipe_guards: tuple[dict[str, Any], ...] = ()
    notes: tuple[str, ...] = ()
    #: Replay scope for this iteration: ``none``, ``full`` or ``piecewise``.
    #: PIECEWISE captures the non-attention subgraph and leaves attention/split
    #: ops eager; it is never a whole-iteration FULL claim.
    replay_scope: str = ""
    #: Declared splitting_ops for PIECEWISE; ``None`` uses the target default
    #: attention boundary.
    splitting_ops: tuple[str, ...] | None = None
    #: Rank-local token count when the execution plan splits the batch (PCP).
    #: ``valid_tokens`` stays the client-visible global count so throughput and
    #: padding accounting are not rewritten by a rank-local view.
    local_tokens: int = 0
    #: Declared plan/work record (strategy, degrees, pairs, local rows).  Kept
    #: separate from the prediction plan so an execution trace can be audited
    #: without re-deriving the split.
    cp_work: tuple[tuple[str, Any], ...] = ()
    #: Comm buffers/collectives this iteration's plan requires.
    cp_comm: tuple[tuple[str, Any], ...] = ()
    implementation_selections: tuple[dict[str, Any], ...] = ()

    def to_dict(self, *, include_ops: bool = True) -> dict[str, Any]:
        payload = {
            "iteration": self.plan.iteration,
            "mode": self.mode,
            "recipe": self.recipe,
            "valid_tokens": self.valid_tokens,
            "padded_tokens": self.padded_tokens,
            "padding_tokens": self.padded_tokens - self.valid_tokens,
            "graph_bucket": self.graph_bucket,
            "replay_scope": self.replay_scope,
            "stage_count": self.stage_count,
            "routing": self.routing.to_dict() if self.routing is not None else None,
            "recipe_guards": [dict(item) for item in self.recipe_guards],
            "notes": list(self.notes),
            "requests": [view.to_dict() for view in self.plan.requests],
            "implementation_selections": list(self.implementation_selections),
        }
        if self.local_tokens:
            payload["local_tokens"] = int(self.local_tokens)
        if self.cp_work:
            payload["cp_work"] = dict(self.cp_work)
        if self.cp_comm:
            payload["cp_comm"] = [dict(self.cp_comm)]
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
    "ProgramFragment", "ResourcePolicy", "RoutingStats", "SemanticAttr",
    "SemanticRef", "SerialPhasePipe", "SerialPhaseSpec", "SerialPhaseUnit",
    "StateEffect", "TensorPrecisionABI", "WorkItem", "WorkSet",
]


INPUT_PORTS_KEY = "fusion_input_ports"
RETAINED_PORTS_KEY = "retained_ports"
CONTROL_METADATA_KEYS = ("control_deps", "control_inputs", "barrier_after",
                         "event_deps", "barrier_deps")
_CONTROL_FAMILIES = frozenset({"event", "barrier"})


@dataclass(frozen=True)
class RetainedPort:
    """One named physical output of a contracted region."""
    value_id: str
    port_id: str
    dtype: str
    shape: tuple[int, ...]
    layout: str
    storage_bytes: int | None
    public: bool = False

    def metadata_record(self) -> tuple:
        return (self.port_id, self.dtype, tuple(self.shape), self.layout,
                self.storage_bytes, bool(self.public))


def _sanitize(value: str) -> str:
    text = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value))
    return text.strip("_") or "value"


def retained_interface(analysis, member_specs: tuple):
    """Primary retained output interface, or ``None`` for a helper region."""
    retained = tuple(getattr(analysis, "retained_outputs", ()))
    primary = []
    for value_id in retained:
        value = analysis.values.get(value_id)
        if value is None or value.producer is None:
            continue
        producer = analysis.ops.get(value.producer)
        if producer is None or not producer.outputs:
            continue
        if producer.outputs[0] != value_id:
            continue
        primary.append(value)
    interfaces = {(value.dtype, tuple(value.shape), value.layout)
                  for value in primary}
    if len(interfaces) > 1:
        raise ValueError("retained_output_interface_mismatch")
    if not primary:
        return None, None
    value = primary[-1]
    spec = next((item for item in member_specs
                 if item.op_id == value.producer), None)
    return value, spec


def _member_key(value) -> str:
    producer = str(value.producer or value.value_id)
    key = _sanitize(producer)
    if value.value_id.startswith(producer + ":"):
        suffix = value.value_id[len(producer) + 1:]
        if suffix and suffix != "out":
            key = f"{key}_{_sanitize(suffix)}"
    return key


def retained_ports(analysis, member_specs: tuple, fused_id: str
                   ) -> tuple[tuple[RetainedPort, ...], dict[str, str], Any]:
    """Distinct named ports for every retained live-out, in causal order."""
    primary_value, _primary_spec = retained_interface(analysis, member_specs)
    primary_id = primary_value.value_id if primary_value is not None else ""
    records: list[RetainedPort] = []
    value_port: dict[str, str] = {}
    used: set[str] = set()
    for value_id in getattr(analysis, "retained_outputs", ()):
        value = analysis.values.get(value_id)
        if value is None or value_id in value_port:
            continue
        if value_id == primary_id:
            port_id = f"{fused_id}:out"
        else:
            stem = _member_key(value)
            port_id = f"{fused_id}:{stem}_out"
            serial = 2
            while port_id in used:
                port_id = f"{fused_id}:{stem}_out_{serial}"
                serial += 1
        used.add(port_id)
        value_port[value_id] = port_id
        records.append(RetainedPort(
            value_id=value_id, port_id=port_id, dtype=value.dtype,
            shape=tuple(int(dim) for dim in value.shape), layout=value.layout,
            storage_bytes=(int(value.storage_bytes)
                           if value.storage_bytes is not None else None),
            public=bool(getattr(value, "public", False))))
    return tuple(records), value_port, primary_value


def metadata_pairs(metadata):
    """Walk mappings or raw pair sequences without collapsing repeated keys."""
    return metadata.items() if isinstance(metadata, Mapping) else metadata


def replace_scalar_metadata(metadata, **updates) -> tuple:
    """Replace selected scalar keys, preserving every unrelated raw pair."""
    kept = tuple((key, value) for key, value in metadata_pairs(metadata)
                 if key not in updates)
    return (*kept, *updates.items())


def _metadata_records(metadata, key):
    """Records from every sequence-valued declaration of ``key``, in order."""
    for name, value in metadata_pairs(metadata):
        if name == key and isinstance(value, (tuple, list)):
            yield from value


def control_value_names(value) -> tuple[str, ...]:
    """Names in one supported control declaration; mapping values are payloads."""
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (tuple, list, Mapping)):
        return tuple(str(item) for item in value)
    return ()


def declared_control_order(metadata) -> tuple[str, ...]:
    """Union every raw control declaration in first-occurrence order."""
    return tuple(dict.fromkeys(
        name for key, value in metadata_pairs(metadata)
        if key in CONTROL_METADATA_KEYS
        for name in control_value_names(value) if name))


def input_port_entries(metadata) -> tuple[tuple[str, str], ...]:
    """All explicit operand occurrences; positional repeats remain intact."""
    entries = []
    for item in _metadata_records(metadata, INPUT_PORTS_KEY):
        if isinstance(item, (tuple, list)) and len(item) == 2:
            dep, port = str(item[0]), str(item[1])
            if dep and port:
                entries.append((dep, port))
    return tuple(entries)


def declared_control_names(metadata) -> frozenset[str]:
    """Names the operator explicitly declares as scheduling-only controls."""
    return frozenset(declared_control_order(metadata))


def is_control_node(node_id: str, ops_by_name: Mapping | None = None) -> bool:
    """True when ``node_id`` names an event/barrier scheduling node."""
    if str(node_id).startswith(("event:", "barrier:")):
        return True
    node = (ops_by_name or {}).get(node_id)
    return getattr(node, "family", "") in _CONTROL_FAMILIES


def control_dependency_names(op, ops_by_name: Mapping | None = None
                             ) -> frozenset[str]:
    """The one canonical data-vs-control dependency classifier.

    Projection and the positional-port helpers both call this function, so a
    dependency can never be control in one place and a tensor in the other.  A
    dependency is control when the operator declares it in its control metadata,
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
    metadata = getattr(op, "metadata", ())
    explicit = {dep for dep, _port in input_port_entries(metadata)}
    names = set(declared_control_names(metadata))
    for dep in getattr(op, "deps", ()):
        dep = str(dep)
        if dep.startswith("control:") or (is_control_node(dep, ops_by_name)
                                          and dep not in explicit):
            names.add(dep)
    return frozenset(names - explicit)


def rewritten_dependencies(op, positions: tuple[tuple[str, str], ...],
                           replacements: Mapping[str, str],
                           ops_by_name: Mapping | None = None) -> tuple[str, ...]:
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
    deps = [str(dep) for dep in getattr(op, "deps", ())]
    ordered = [dep for dep in deps if dep in controls or dep in data]
    ordered.extend(dep for dep in deps if dep not in ordered)
    ordered.extend(dep for dep in data if dep not in ordered)
    return tuple(dict.fromkeys(
        str(replacements.get(dep, dep)) for dep in ordered))


def operand_ports(deps: tuple[str, ...], metadata: Mapping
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
    for dep, port in input_port_entries(metadata):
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


def full_operand_ports(op, ops_by_name: Mapping | None = None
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
    deps = tuple(str(dep) for dep in getattr(op, "deps", ()))
    metadata = getattr(op, "metadata", ())
    controls = control_dependency_names(op, ops_by_name)
    data_deps = tuple(dep for dep in deps if dep not in controls)
    implied = operand_ports(data_deps, metadata)
    explicit = input_port_entries(metadata)
    if explicit and len(explicit) >= len(implied) \
            and set(data_deps) <= {dep for dep, _port in explicit}:
        # Preserve the complete declared sequence verbatim: it can carry more
        # boundary tensors than deduplicated scheduling producers.
        return explicit
    return tuple((dep, port) for dep, port, _explicit in implied)


def replace_input_ports(metadata: tuple,
                        entries: tuple[tuple[str, str], ...]) -> tuple:
    """Replace every declared operand binding with ``entries``."""
    kept = tuple((key, value) for key, value in metadata_pairs(metadata)
                 if key != INPUT_PORTS_KEY)
    if not entries:
        return kept
    return (*kept, (INPUT_PORTS_KEY, tuple(entries)))


def merge_input_ports(metadata: tuple, entries: tuple[tuple[str, str], ...]
                      ) -> tuple:
    """Append new producer-port bindings without disturbing earlier ones."""
    if not entries:
        return metadata
    return replace_input_ports(metadata, (*input_port_entries(metadata), *entries))


def event_control_rewrite(op, replacements: Mapping[str, str],
                          ops_by_name: Mapping | None = None
                          ) -> tuple[tuple[str, ...], tuple]:
    """Split a cross-stream rewrite into control deps and data operands.

    A generated ``event:wait:*`` is a scheduling/control edge, never a tensor.
    The complete positional data-operand sequence is materialized from the
    operator *before* any producer in ``deps`` is replaced, using the shared
    :func:`control_dependency_names` classifier, so projection still resolves
    the original producer ports (including a repeated occurrence) and an
    existing caller control event is never promoted to a tensor operand.  Only
    the scheduling tuple is deduplicated; the ordered expression is kept
    verbatim.  An already-materialized ``fusion_input_ports`` sequence is
    preserved unchanged.
    """
    deps = tuple(dict.fromkeys(str(replacements.get(dep, dep))
                               for dep in getattr(op, "deps", ())))
    metadata = replace_input_ports(getattr(op, "metadata", ()),
                                   full_operand_ports(op, ops_by_name))
    return deps, metadata


def restore_input_ports(metadata: tuple,
                        origins: Mapping[str, tuple[str, ...]]) -> tuple:
    """Restore original producer ids when generated events are stripped."""
    entries = input_port_entries(metadata)
    if not entries or not origins:
        return metadata
    restored = []
    for dep, port in entries:
        origin = origins.get(dep)
        if origin is None:
            restored.append((dep, port))
        elif len(origin) == 1:
            restored.append((origin[0], port))
    rewritten = tuple(restored)
    if rewritten == entries:
        return metadata
    return replace_input_ports(metadata, rewritten)


def projected_ports(metadata) -> tuple[RetainedPort, ...]:
    """Parse the retained-port records embedded in a fused ``OpSpec``."""
    found = []
    for item in _metadata_records(metadata, RETAINED_PORTS_KEY):
        if not isinstance(item, (tuple, list)) or len(item) < 5:
            continue
        port_id, dtype, shape, layout, storage = item[:5]
        public = bool(item[5]) if len(item) > 5 else False
        found.append(RetainedPort(
            value_id=str(port_id), port_id=str(port_id), dtype=str(dtype),
            shape=tuple(int(dim) for dim in shape), layout=str(layout),
            storage_bytes=(int(storage) if storage is not None else None),
            public=public))
    return tuple(found)


PCP_GDN_HUPDATE_RECIPE = "pcp_gdn_hupdate"
PCP_GDN_HUPDATE_ABIS = frozenset({
    PCP_GDN_HUPDATE_RECIPE,
    "chunk_gated_delta_rule_fwd_hupdate",
    "chunk_gated_delta_rule_fwd_kernel_hupdate_blockdim64",
})


@dataclass(frozen=True, slots=True)
class Work:
    """Matrix FLOPs by compute precision; other resources retain physical units."""

    matrix: Mapping[str, float] = field(default_factory=dict)
    resources: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if "cube" in self.resources:
            raise ValueError("matrix_work_requires_explicit_precision")
        if any(not math.isfinite(v) or v < 0
               for v in (*self.matrix.values(), *self.resources.values())):
            raise ValueError("physical_work_must_be_finite_and_nonnegative")

    def __add__(self, other: Work) -> Work:
        def merge(a, b):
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
            (abi.compute_dtype if abi else "")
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
        metadata = dict(op.metadata or ())
        for key, role in (("mte1_bytes", "mte1"), ("fixpipe_bytes", "fixpipe")):
            val = float(metadata.get(key, 0.0) or 0.0)
            if val:
                resources[role] = resources.get(role, 0.0) + val
        for role, value in dict(metadata.get("resource_work", {})).items():
            val = float(value)
            if not val:
                continue
            role_name = str(role)
            if role_name == "cube":
                if not matrix:
                    matrix[resolved_dtype] = val
                continue
            resources[role_name] = resources.get(role_name, 0.0) + val
        return cls(matrix, resources)

    def apply(self, op: OpSpec) -> OpSpec:
        resources = dict(self.resources)
        fields = {name: resources.pop(role, 0) for role, name in (
            ("hbm", "hbm_bytes"), ("mte2", "mte2_bytes"), ("mte3", "mte3_bytes"),
            ("vector", "vector_ops"), ("link", "link_bytes"),
        )}
        metadata = dict(op.metadata)
        # Replace the analytical envelope completely, including extended roles.
        for key in ("resource_work", "mte1_bytes", "fixpipe_bytes"):
            metadata.pop(key, None)
        if resources:
            metadata["resource_work"] = resources
        total_flops = sum(v for v in self.matrix.values() if v)
        matrix_items = tuple(sorted((k, v) for k, v in self.matrix.items() if k and v))
        return replace(op, **fields, flops=total_flops,
                       matrix_flops=matrix_items,
                       metadata=tuple(sorted(metadata.items())))
