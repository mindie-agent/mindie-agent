# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Per-die resource bounds for user-declared work before implementation binding."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, prod
from typing import Literal

from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir.bindings import PrimitiveTableBinding, canonical_sha256
from mindie_agent.sim.ir.leaf_program import ComputePrecision
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.primitives.loader import resolve_sim_rate_overlay
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.runtime_contracts import Case

_US_PER_S = 1_000_000
_MX_GROUP = 32


@dataclass(frozen=True, slots=True)
class FormulaTensorSpec:
    """Dense operand with independently packed rows and an optional on-chip source."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    hbm_resident: bool = True
    port: str = ""
    version: int = 0

    def __post_init__(self) -> None:
        if not self.name.strip() or type(self.shape) is not tuple or not self.shape or any(
            type(size) is not int or size < 1 for size in self.shape
        ):
            raise ModelingError(f"formula_invalid_tensor:{self.name}:{self.shape}")
        if type(self.version) is not int or self.version < 0 or type(self.hbm_resident) is not bool:
            raise ModelingError(f"formula_invalid_operand_state:{self.name}")
        dtype_bytes(self.dtype)

    @property
    def num_elements(self) -> int:
        return prod(self.shape)

    @property
    def byte_size(self) -> int:
        rows, width = prod(self.shape[:-1]), self.shape[-1]
        num, den = dtype_bytes(self.dtype).as_integer_ratio()
        if den == _MX_GROUP:
            # Each MX scale describes a full group, including the padded tail.
            return rows * ((width + den - 1) // den) * num
        return rows * ((width * num + den - 1) // den)

    def signature(self) -> tuple[str, tuple[int, ...], str, bool, str, int]:
        return self.name, self.shape, self.dtype, self.hbm_resident, self.port, self.version


def _valid_work(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0


@dataclass(frozen=True, slots=True)
class FormulaKernelSpec:
    """Arithmetic counts are explicit. Equations identify the math and are never executed."""

    name: str
    equations: tuple[str, ...]
    inputs: tuple[FormulaTensorSpec, ...] = ()
    outputs: tuple[FormulaTensorSpec, ...] = ()
    weights: tuple[FormulaTensorSpec, ...] = ()
    matrix_flops: tuple[tuple[ComputePrecision, float], ...] = ()
    vector_ops_fp32: float = 0.0
    atomic_ops: tuple[LogicalOpNode, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.equations or not all(eq.strip() for eq in self.equations):
            raise ModelingError("formula_equations_required")
        operands = (*self.inputs, *self.weights, *self.outputs)
        if len({t.name for t in operands}) != len(operands):
            raise ModelingError(f"formula_duplicate_operand:{self.name}")
        if not _valid_work(self.vector_ops_fp32) or any(
            not dtype.strip() or not _valid_work(work) for dtype, work in self.matrix_flops
        ):
            raise ModelingError(f"formula_invalid_work:{self.name}")

    def resolved_abi_signature(self) -> str:
        groups = tuple(tuple(t.signature() for t in group) for group in (self.inputs, self.weights, self.outputs))
        work = tuple((precision, float(count)) for precision, count in self.matrix_flops)
        digest = canonical_sha256((self.name, self.equations, groups, work, float(self.vector_ops_fp32), self.atomic_ops))
        return f"formula:{self.name}:{digest}"


@dataclass(frozen=True, slots=True)
class FormulaKernelEvaluation:
    """Unbound resource limits excluding tiling, scheduling, cache reuse and launch latency."""

    name: str
    abi_signature_id: str
    composed_equations: tuple[str, ...]
    sku: str
    read_bytes: int
    write_bytes: int
    cube_us: float
    vector_us: float
    hbm_us: float
    dominant_pipe: Literal["cube", "vector", "hbm"]
    resource_limit_us: float
    calibration_sha256: str
    binding_state: Literal["unbound_formula_projection"] = "unbound_formula_projection"
    has_unbound_formula_ops: Literal[True] = True

    def to_dict(self) -> JsonObject:
        return {
            "name": self.name, "abi_signature_id": self.abi_signature_id, "sku": self.sku,
            "composed_equations": list(self.composed_equations), "binding_state": self.binding_state,
            "has_unbound_formula_ops": self.has_unbound_formula_ops, "dominant_pipe": self.dominant_pipe,
            "read_bytes": self.read_bytes, "write_bytes": self.write_bytes, "cube_us": self.cube_us,
            "vector_us": self.vector_us, "hbm_us": self.hbm_us, "resource_limit_us": self.resource_limit_us,
            "calibration_sha256": self.calibration_sha256,
        }


def _supply(hardware: Case | Hardware | Device | DatapathCapabilitySpec) -> tuple[DatapathCapabilitySpec, float]:
    if isinstance(hardware, DatapathCapabilitySpec):
        return hardware, 0.0
    if isinstance(hardware, Case):
        placement = hardware.machine.validate_placement(hardware.runtime.parallel)
        ranks = placement.stage_ranks(0, 0)
        if not ranks:
            raise ModelingError("formula_placement_required")
        die = placement.die_for_rank(ranks[0])
    elif isinstance(hardware, Hardware):
        if not hardware.dies or not hardware.homogeneous:
            raise ModelingError("formula_homogeneous_die_required")
        die = hardware.dies[0]
    else:
        die = hardware
    return datapath_for_die(die), next((rate for pipe, rate in die.rates if pipe == "vector"), 0.0)


def _active_share(active: int | None, total: int, kind: str) -> float:
    if total <= 0 or (active is not None and (type(active) is not int or not 0 < active <= total)):
        raise ModelingError(f"formula_invalid_core_count:{kind}:{active}:{total}")
    return 1.0 if active is None else active / total


def _service_us(work: float, rate: float, resource: str) -> float:
    if work == 0:
        return 0.0
    if not isfinite(rate) or rate <= 0:
        raise ModelingError(f"formula_rate_required:{resource}")
    return work * _US_PER_S / rate


def evaluate_formula_kernel(
    spec: FormulaKernelSpec, hardware: Case | Hardware | Device | DatapathCapabilitySpec, *,
    primitive_table: Slot[PrimitiveTable | PrimitiveTableBinding] = EMPTY_SLOT,
    active_aic: int | None = None, active_aiv: int | None = None,
) -> FormulaKernelEvaluation:
    """Sum work serialized on each resource and bound overlap by the slowest resource."""
    datapath, vector_rate = _supply(hardware)
    cube_share = _active_share(active_aic, datapath.aic_count, "aic")
    vector_share = _active_share(active_aiv, datapath.aiv_count, "aiv")
    read = sum(t.byte_size for t in (*spec.inputs, *spec.weights) if t.hbm_resident)
    write = sum(t.byte_size for t in spec.outputs if t.hbm_resident)
    read_rate = datapath.hbm_read_bytes_per_s.value_or(0.0)
    write_rate = datapath.hbm_write_bytes_per_s.value_or(0.0)
    alpha = datapath.hbm_rw_alpha
    calibration = ""
    peaks: dict[str, float] = {}
    if primitive_table.present:
        overlay = resolve_sim_rate_overlay(primitive_table.value, datapath, sku=datapath.sku)
        calibration = overlay.envelope_sha256
        read_rate = overlay.hbm_read_bytes_per_s.value_or(read_rate)
        write_rate = overlay.hbm_write_bytes_per_s.value_or(write_rate)
        alpha = overlay.hbm_rw_alpha.value_or(alpha)
        for name, rate in overlay.rates:
            if name == "vector":
                vector_rate = rate
        peaks.update(overlay.compute_peaks)
    cube_times: list[float] = []
    for dtype, work in spec.matrix_flops:
        fmt = canonical_format(dtype)
        peak = peaks[fmt] if fmt in peaks else datapath.cube_peak(fmt)
        cube_times.append(_service_us(work, peak * cube_share, fmt))
    cube = fsum(cube_times)
    vector = _service_us(spec.vector_ops_fp32, vector_rate * vector_share, "vector")
    hbm = hbm_service_time(
        _service_us(read, read_rate, "hbm_read"), _service_us(write, write_rate, "hbm_write"), alpha,
    )
    limit = max(cube, vector, hbm)
    if not isfinite(limit) or limit <= 0:
        raise ModelingError(f"formula_work_required:{spec.name}")
    return FormulaKernelEvaluation(
        spec.name, spec.resolved_abi_signature(), spec.equations, datapath.sku, read, write,
        cube, vector, hbm, "cube" if cube == limit else "vector" if vector == limit else "hbm", limit, calibration,
    )
