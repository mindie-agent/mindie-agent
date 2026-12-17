# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Isolated single-operator / formula-kernel modeling and extension registry namespace.

[Role] Serve as the clean ``mindie_agent.sim.expert`` anchor without importing
  retired ``sim/public``, ``sim/compose``, ``sim/stacks``, or ``sim/schema/case``.
[Invariants]
  * Formula evaluations always stamp ``binding_state="unbound_formula_projection"``
    and ``admission_tier="counterfactual_hypothesis"`` — never production shipping.
  * Extension registration rejects reserved ``"core"`` provider spoofing and
    duplicate names.
[Timeouts & Locks] Pure in-memory arithmetic and isolated registry dictionaries.
[Side-Effect Policy] Registry mutations are explicit on ``ExpertRegistry`` instances.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, prod
from typing import Final, Literal

from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ModelingError,
    PrimitiveTableBinding,
    canonical_sha256,
)
from mindie_agent.sim.ir.cache_abi import dtype_bytes
from mindie_agent.sim.ir.comparison import (
    COUNTERFACTUAL_ADMISSION_TIER,
    CounterfactualAdmissionTier,
)
from mindie_agent.sim.ir.leaf_program import ComputePrecision
from mindie_agent.sim.primitives.loader import resolve_sim_rate_overlay
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.hardware import Device, Hardware

ExpertExtensionKind = Literal[
    "operator_leaf",
    "rewrite_rule",
    "formula_kernel",
    "stack_rule",
]
DominantPipe = Literal["cube", "vector", "hbm"]
FormulaBindingState = Literal["unbound_formula_projection"]

RESERVED_CORE_PROVIDER: Final[str] = "core"
_US_PER_SECOND: Final[float] = 1_000_000.0
_MX_GROUP_ELEMS: Final[int] = 32
_VALID_EXTENSION_KINDS: Final[frozenset[str]] = frozenset({
    "operator_leaf",
    "rewrite_rule",
    "formula_kernel",
    "stack_rule",
})


def _valid_work(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0.0


@dataclass(frozen=True, slots=True)
class OperatorFormulaOperand:
    """Typed single-operator operand using canonical ``DTypeCode``."""

    name: str
    shape: tuple[int, ...]
    dtype: DTypeCode
    hbm_resident: bool = True

    def __post_init__(self) -> None:
        if (
            not self.name.strip()
            or not self.shape
            or any(type(dim) is not int or dim < 1 for dim in self.shape)
        ):
            raise ModelingError(f"expert_invalid_operand:{self.name}:{self.shape}")
        if not isinstance(self.dtype, DTypeCode):
            raise ModelingError(f"expert_invalid_operand_dtype:{self.dtype!r}")
        if type(self.hbm_resident) is not bool:
            raise ModelingError(f"expert_invalid_operand_residency:{self.name}")

    @property
    def num_elements(self) -> int:
        return prod(self.shape)

    @property
    def byte_size(self) -> int:
        rows, width = prod(self.shape[:-1]), self.shape[-1]
        num, den = dtype_bytes(self.dtype.value).as_integer_ratio()
        if den == _MX_GROUP_ELEMS:
            return rows * ((width + den - 1) // den) * num
        return rows * ((width * num + den - 1) // den)


@dataclass(frozen=True, slots=True)
class OperatorFormulaSpec:
    """Explicit arithmetic and operand specification for a Layer-1 unbound formula kernel."""

    name: str
    equations: tuple[str, ...]
    inputs: tuple[OperatorFormulaOperand, ...] = ()
    outputs: tuple[OperatorFormulaOperand, ...] = ()
    weights: tuple[OperatorFormulaOperand, ...] = ()
    matrix_flops: tuple[tuple[ComputePrecision, float], ...] = ()
    vector_ops_fp32: float = 0.0

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.equations or not all(eq.strip() for eq in self.equations):
            raise ModelingError("expert_formula_equations_required")
        operands = (*self.inputs, *self.weights, *self.outputs)
        if len({op.name for op in operands}) != len(operands):
            raise ModelingError(f"expert_formula_duplicate_operand:{self.name}")
        if not _valid_work(self.vector_ops_fp32) or any(
            not prec.strip() or not _valid_work(work) for prec, work in self.matrix_flops
        ):
            raise ModelingError(f"expert_formula_invalid_work:{self.name}")

    def resolved_abi_signature(self) -> str:
        groups = tuple(
            tuple((op.name, op.shape, op.dtype.value, op.hbm_resident) for op in group)
            for group in (self.inputs, self.weights, self.outputs)
        )
        work = tuple((prec, float(count)) for prec, count in self.matrix_flops)
        digest = canonical_sha256((self.name, self.equations, groups, work, float(self.vector_ops_fp32)))
        return f"formula:{self.name}:{digest}"


@dataclass(frozen=True, slots=True)
class OperatorFormulaReport:
    """Unbound per-die resource limit projection for a formula kernel."""

    name: str
    abi_signature_id: str
    equations: tuple[str, ...]
    sku: str
    read_bytes: int
    write_bytes: int
    cube_us: float
    vector_us: float
    hbm_us: float
    dominant_pipe: DominantPipe
    resource_limit_us: float
    table_sha256: str = ""
    binding_state: FormulaBindingState = "unbound_formula_projection"
    admission_tier: CounterfactualAdmissionTier = COUNTERFACTUAL_ADMISSION_TIER


def _resolve_supply(
    hardware: DatapathCapabilitySpec | Device | Hardware,
) -> tuple[DatapathCapabilitySpec, float]:
    if isinstance(hardware, DatapathCapabilitySpec):
        return hardware, 0.0
    if isinstance(hardware, Hardware):
        if not hardware.dies or not hardware.homogeneous:
            raise ModelingError("expert_formula_homogeneous_die_required")
        die = hardware.dies[0]
    else:
        die = hardware
    return datapath_for_die(die), next((rate for pipe, rate in die.rates if pipe == "vector"), 0.0)


def _core_share(active: int | None, total: int, label: str) -> float:
    if total <= 0 or (active is not None and (type(active) is not int or not 0 < active <= total)):
        raise ModelingError(f"expert_invalid_core_count:{label}:{active}:{total}")
    return 1.0 if active is None else active / total


def _service_us(work: float, rate: float, resource: str) -> float:
    if work == 0.0:
        return 0.0
    if not isfinite(rate) or rate <= 0.0:
        raise ModelingError(f"expert_formula_rate_required:{resource}")
    return work * _US_PER_SECOND / rate


def evaluate_operator_formula(
    spec: OperatorFormulaSpec,
    hardware: DatapathCapabilitySpec | Device | Hardware,
    *,
    primitive_table: PrimitiveTable | PrimitiveTableBinding | None = None,
    active_aic: int | None = None,
    active_aiv: int | None = None,
) -> OperatorFormulaReport:
    """Evaluate a Layer-1 unbound formula kernel against per-die hardware supply."""
    datapath, vector_rate = _resolve_supply(hardware)
    cube_share = _core_share(active_aic, datapath.aic_count, "aic")
    vector_share = _core_share(active_aiv, datapath.aiv_count, "aiv")
    read_bytes = sum(op.byte_size for op in (*spec.inputs, *spec.weights) if op.hbm_resident)
    write_bytes = sum(op.byte_size for op in spec.outputs if op.hbm_resident)
    read_rate = datapath.hbm_read_bytes_per_s.value_or(0.0)
    write_rate = datapath.hbm_write_bytes_per_s.value_or(0.0)
    alpha = datapath.hbm_rw_alpha
    table_sha = ""
    peaks: dict[str, float] = {}
    if primitive_table is not None:
        overlay = resolve_sim_rate_overlay(primitive_table, datapath, sku=datapath.sku)
        table_sha = overlay.envelope_sha256
        read_rate = overlay.hbm_read_bytes_per_s.value_or(read_rate)
        write_rate = overlay.hbm_write_bytes_per_s.value_or(write_rate)
        alpha = overlay.hbm_rw_alpha.value_or(alpha)
        for pipe_name, rate in overlay.rates:
            if pipe_name == "vector":
                vector_rate = rate
        peaks.update(overlay.compute_peaks)
    cube_times = [
        _service_us(
            work,
            (peaks[fmt] if fmt in peaks else datapath.cube_peak(fmt)) * cube_share,
            fmt,
        )
        for prec, work in spec.matrix_flops
        for fmt in (canonical_format(prec),)
    ]
    cube_us = fsum(cube_times)
    vector_us = _service_us(spec.vector_ops_fp32, vector_rate * vector_share, "vector")
    hbm_us = hbm_service_time(
        _service_us(read_bytes, read_rate, "hbm_read"),
        _service_us(write_bytes, write_rate, "hbm_write"),
        alpha,
    )
    limit = max(cube_us, vector_us, hbm_us)
    if not isfinite(limit) or limit <= 0.0:
        raise ModelingError(f"expert_formula_work_required:{spec.name}")
    dominant: DominantPipe = (
        "cube" if cube_us == limit else "vector" if vector_us == limit else "hbm"
    )
    return OperatorFormulaReport(
        name=spec.name,
        abi_signature_id=spec.resolved_abi_signature(),
        equations=spec.equations,
        sku=datapath.sku,
        read_bytes=read_bytes,
        write_bytes=write_bytes,
        cube_us=cube_us,
        vector_us=vector_us,
        hbm_us=hbm_us,
        dominant_pipe=dominant,
        resource_limit_us=limit,
        table_sha256=table_sha,
    )


def simulate_single_operator(
    spec: OperatorFormulaSpec,
    hardware: DatapathCapabilitySpec | Device | Hardware,
    *,
    primitive_table: PrimitiveTable | PrimitiveTableBinding | None = None,
    active_aic: int | None = None,
    active_aiv: int | None = None,
) -> OperatorFormulaReport:
    """Single-operator formula ceiling evaluation alias for ``mindie_agent.sim.expert``."""
    return evaluate_operator_formula(
        spec,
        hardware,
        primitive_table=primitive_table,
        active_aic=active_aic,
        active_aiv=active_aiv,
    )


@dataclass(frozen=True, slots=True)
class ExpertExtension:
    """Typed descriptor for a registered custom operator, rewrite, formula, or stack rule."""

    name: str
    provider: str
    version: str
    kind: ExpertExtensionKind
    description: str = ""
    entry_ref: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.provider.strip() or not self.version.strip():
            raise ModelingError("expert_extension_identity_required")
        if self.provider.strip().lower() == RESERVED_CORE_PROVIDER:
            raise ModelingError("expert_extension_reserved_core_provider")
        if self.kind not in _VALID_EXTENSION_KINDS:
            raise ModelingError(f"expert_extension_invalid_kind:{self.kind}")


def _extension_name(ext: ExpertExtension) -> str:
    return ext.name


class ExpertRegistry:
    """Isolated registry for user-supplied expert extensions without mutating core tables."""

    def __init__(self) -> None:
        self._items: dict[str, ExpertExtension] = {}

    def register(self, ext: ExpertExtension) -> ExpertExtension:
        if ext.name in self._items:
            raise ModelingError(f"expert_extension_duplicate:{ext.name}")
        self._items[ext.name] = ext
        return ext

    def get(self, name: str) -> ExpertExtension:
        return self[name]

    def __getitem__(self, name: str) -> ExpertExtension:
        if name not in self._items:
            raise KeyError(f"expert_extension_not_found:{name}")
        return self._items[name]

    def list_extensions(
        self, *, kind: ExpertExtensionKind | None = None,
    ) -> tuple[ExpertExtension, ...]:
        items = sorted(self._items.values(), key=_extension_name)
        if kind is not None:
            items = [ext for ext in items if ext.kind == kind]
        return tuple(items)

    def unregister(self, name: str) -> None:
        if name not in self._items:
            raise KeyError(f"expert_extension_not_found:{name}")
        del self._items[name]

    def clear(self) -> None:
        self._items.clear()


DEFAULT_EXPERT_REGISTRY: Final[ExpertRegistry] = ExpertRegistry()


def register_extension(ext: ExpertExtension) -> ExpertExtension:
    return DEFAULT_EXPERT_REGISTRY.register(ext)


def get_extension(name: str) -> ExpertExtension:
    return DEFAULT_EXPERT_REGISTRY[name]


def list_extensions(
    *, kind: ExpertExtensionKind | None = None,
) -> tuple[ExpertExtension, ...]:
    return DEFAULT_EXPERT_REGISTRY.list_extensions(kind=kind)


def unregister_extension(name: str) -> None:
    DEFAULT_EXPERT_REGISTRY.unregister(name)


def clear_extensions() -> None:
    DEFAULT_EXPERT_REGISTRY.clear()
