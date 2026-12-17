# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Closed mathematical stages and the byte ledger for a single fused kernel.

Names denote immutable tensor values. Shape inference uses only axis labels and
declared operands. No expression is evaluated as Python or looked up by model.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from math import isfinite, prod
from typing import Final, Literal, TypeAlias, get_args

from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.leaf_program import ComputePrecision
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.spec.overrides import UNSET, UnsetType

_MX_GROUP = 32
_GEMM_RANK = 2
_GROUPED_RANK = 3
_FMA_FLOPS = 2

FormulaPrecision: TypeAlias = ComputePrecision | Literal["fp4", "fp8"]
FormulaLinkTier: TypeAlias = Literal["d2d_intra_node", "d2d_superpod", "d2d_inter_node", "d2d_inter_pod"]
VectorKind: TypeAlias = Literal[
    "rmsnorm", "layernorm", "softmax", "topk", "silu_mul", "quantize_mxfp8",
    "quantize_mxfp4", "quantize_fp8", "dequantize", "reduce_sum", "reduce_max", "elementwise",
]


COMPUTE_MODES: Final[tuple[ComputePrecision, ...]] = get_args(ComputePrecision)
VECTOR_KINDS: Final[tuple[VectorKind, ...]] = get_args(VectorKind)
LINK_TIERS: Final[tuple[FormulaLinkTier, ...]] = get_args(FormulaLinkTier)


def _ceil_div(value: int, width: int) -> int:
    return (value + width - 1) // width


def _count(value: int) -> bool:
    return type(value) is int and value >= 0


def _valid_work(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0


@dataclass(frozen=True, slots=True)
class FormulaTensorSpec:
    """Dense operand with independently packed rows and an optional on-chip source."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    hbm_resident: bool = True
    port: str = ""
    version: int = 0
    accessed_rows: Slot[int] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if not self.name.strip() or type(self.shape) is not tuple or not self.shape or any(
            type(size) is not int or size < 1 for size in self.shape
        ):
            raise ModelingError(f"formula_invalid_tensor:{self.name}:{self.shape}")
        if not _count(self.version) or type(self.hbm_resident) is not bool:
            raise ModelingError(f"formula_invalid_operand_state:{self.name}")
        if self.accessed_rows.present and (
            not _count(self.accessed_rows.value) or self.accessed_rows.value > prod(self.shape[:-1])
        ):
            raise ModelingError(f"formula_invalid_accessed_rows:{self.name}")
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
            return rows * _ceil_div(width, den) * num
        return rows * _ceil_div(width * num, den)

    @property
    def accessed_bytes(self) -> int:
        """Packed traffic may cover fewer rows than the declared storage of a grouped tensor."""
        if not self.accessed_rows.present:
            return self.byte_size
        return self.accessed_rows.value * (self.byte_size // prod(self.shape[:-1]))

    def signature(self) -> tuple[str, tuple[int, ...], str, bool, str, int, Slot[int]]:
        return self.name, self.shape, self.dtype, self.hbm_resident, self.port, self.version, self.accessed_rows


@dataclass(frozen=True, slots=True)
class ContractionStage:
    """Binary einsum, optionally ragged over experts or masked over the first two result axes.

    Packed grouped GEMM uses mk,enk->mn with a distribution summing to M.
    For emk,enk->emn the M axis is padded, and counts describe the valid rows.
    The declared result dtype is the FIX output after the accumulator cast.
    """

    inputs: tuple[str, str]
    output: str
    einsum: str
    precision: FormulaPrecision | Literal["auto"] = "auto"
    accumulator_dtype: Literal["auto", "fp32", "int32"] = "auto"
    tile_m: int = 0
    tile_n: int = 0
    active_groups: int = 0
    expert_token_distribution: tuple[int, ...] = field(default_factory=tuple)
    causal: Literal["none", "exclusive", "inclusive"] = "none"
    epilogue: Literal["none", "relu"] = "none"

    def __post_init__(self) -> None:
        if type(self.inputs) is not tuple or len(self.inputs) != _GEMM_RANK:
            raise ModelingError("formula_binary_contraction_required")
        if (not _count(self.tile_m) or not _count(self.tile_n)
                or bool(self.tile_m) != bool(self.tile_n)):
            raise ModelingError("formula_invalid_tile_geometry")
        if (not _count(self.active_groups) or type(self.expert_token_distribution) is not tuple
                or any(not _count(n) for n in self.expert_token_distribution)):
            raise ModelingError("formula_invalid_group_counts")
        if (self.accumulator_dtype not in ("auto", "fp32", "int32")
                or self.causal not in ("none", "exclusive", "inclusive")
                or self.epilogue not in ("none", "relu")):
            raise ModelingError("formula_invalid_contraction_mode")


@dataclass(frozen=True, slots=True)
class VectorStage:
    """Last-axis row algebra by default. Top-k derives k from the output extent."""

    kind: VectorKind
    inputs: tuple[str, ...]
    output: str
    axis: int = -1
    ops_per_element: int = 1
    tile_elements: int = 0
    topk_method: Literal["repeated_max", "tournament"] = "repeated_max"

    def __post_init__(self) -> None:
        if self.kind not in VECTOR_KINDS or type(self.inputs) is not tuple or not self.inputs:
            raise ModelingError(f"formula_invalid_vector_stage:{self.kind}")
        if (type(self.axis) is not int or not _count(self.tile_elements)
                or not _count(self.ops_per_element) or not self.ops_per_element
                or (self.kind != "elementwise" and self.ops_per_element != 1)
                or self.topk_method not in ("repeated_max", "tournament")
                or (self.kind != "topk" and self.topk_method != "repeated_max")):
            raise ModelingError(f"formula_invalid_vector_options:{self.kind}")


FormulaStage: TypeAlias = ContractionStage | VectorStage


def formula_precision(name: str) -> ComputePrecision:
    """Resolve storage aliases to a closed Cube mode supported by the existing IR."""
    if name in ("mx_fp4", "mxfp4_e2m1"):
        return "mxfp4"
    if name in ("mx_fp8", "mxfp8_e4m3"):
        return "mxfp8"
    if name == "fp4":
        return "fp4_e2m1"
    if name in ("fp8", "fp8_e4m3fn"):
        return "fp8_e4m3"
    return operator_choice(canonical_format(name), COMPUTE_MODES)


def _precision(stage: ContractionStage, left: FormulaTensorSpec, right: FormulaTensorSpec) -> ComputePrecision:
    wider = right if dtype_bytes(right.dtype) > dtype_bytes(left.dtype) else left
    mode = formula_precision(wider.dtype if stage.precision == "auto" else stage.precision)
    accumulator = "int32" if mode in ("int8", "int4") else "fp32"
    if stage.accumulator_dtype not in ("auto", accumulator):
        raise ModelingError(f"formula_invalid_accumulator:{mode}:{stage.accumulator_dtype}")
    return mode


@dataclass(frozen=True, slots=True)
class _Group:
    active: int
    total_rows: int
    tiles_m: int
    skew: float


@dataclass(frozen=True, slots=True)
class _Product:
    precision: ComputePrecision
    flops: int
    fixpipe: int
    elements: int
    tiles: int
    skew: float
    group: Slot[_Group] = EMPTY_SLOT


def _axes(einsum: str, operands: tuple[FormulaTensorSpec, FormulaTensorSpec],
          output: FormulaTensorSpec) -> tuple[str, str, str, dict[str, int]]:
    source, arrow, result = "".join(einsum.split()).partition("->")
    lhs, comma, rhs = source.partition(",")
    if (not arrow or not comma or any(not axis.isascii() or not axis.isalpha()
                                      for axis in (lhs, rhs, result) if axis)
            or len(set(result)) != len(result)):
        raise ModelingError(f"formula_invalid_einsum:{einsum}")
    dimensions: dict[str, int] = {}
    for labels, tensor in zip((lhs, rhs), operands, strict=True):
        if len(labels) != len(tensor.shape):
            raise ModelingError(f"formula_einsum_rank:{tensor.name}:{labels}")
        for label, extent in zip(labels, tensor.shape, strict=True):
            if label in dimensions and dimensions[label] != extent:
                raise ModelingError(f"formula_einsum_dimension:{label}:{tensor.name}")
            dimensions[label] = extent
    # The tensor contract uses a single packed element for a scalar, as in reduce_sum.
    if (not set(result).issubset(dimensions)
            or output.shape != (tuple(dimensions[label] for label in result) or (1,))):
        raise ModelingError(f"formula_einsum_output:{output.name}:{result}")
    return lhs, rhs, result, dimensions


def _group_rows(stage: ContractionStage, lhs: str, rhs: str, result: str,
                dims: dict[str, int]) -> _Group:
    # The leading expert index selects one matrix per row. It is never a reduction.
    batched = len(lhs) == _GROUPED_RANK
    if (stage.causal != "none" or len(rhs) != _GROUPED_RANK or len(lhs) not in (_GEMM_RANK, _GROUPED_RANK)
            or len(set(lhs + rhs)) != _GROUPED_RANK + 1
            or lhs[-1] != rhs[-1] or (batched and lhs[0] != rhs[0])
            or result != lhs[:-1] + rhs[-2]):
        raise ModelingError(f"formula_invalid_grouped_einsum:{stage.einsum}")
    rows, groups = dims[lhs[-2]], dims[rhs[0]]
    counts = stage.expert_token_distribution
    if not counts:
        active = stage.active_groups or groups
        if active > groups or (not batched and rows % active):
            raise ModelingError("formula_invalid_active_groups")
        per_expert = rows if batched else rows // active
        tiles = active * _ceil_div(per_expert, stage.tile_m) if stage.tile_m else 0
        return _Group(active, active * per_expert, tiles, 1.0)
    active = sum(n > 0 for n in counts)
    if (not active or len(counts) > groups or stage.active_groups not in (0, active)
            or (batched and max(counts) > rows) or (not batched and sum(counts) != rows)):
        raise ModelingError("formula_invalid_expert_distribution")
    total = sum(counts)
    tiles = sum(_ceil_div(n, stage.tile_m) for n in counts) if stage.tile_m else 0
    return _Group(active, total, tiles, max(counts) * active / total)


def _tile_prefix(stop: int, width: int) -> int:
    """Sum ceil(i / width) over i in [0, stop), without enumerating queries."""
    complete, tail = divmod(max(0, stop - 1), width)
    return complete * (complete + 1) // 2 * width + (complete + 1) * tail


def _contraction(stage: ContractionStage, left: FormulaTensorSpec, right: FormulaTensorSpec,
                 out: FormulaTensorSpec) -> _Product:
    lhs, rhs, result, dims = _axes(stage.einsum, (left, right), out)
    mode = _precision(stage, left, right)
    reduction = prod(size for label, size in dims.items() if label not in result)
    elements, writeback = out.num_elements, out.byte_size
    tiles = 0
    group: Slot[_Group] = EMPTY_SLOT
    skew = 1.0
    if stage.active_groups or stage.expert_token_distribution:
        geometry = _group_rows(stage, lhs, rhs, result, dims)
        group = Slot.of(geometry)
        skew = geometry.skew
        reduction = dims[lhs[-1]]
        elements = geometry.total_rows * out.shape[-1]
        writeback = geometry.total_rows * (out.byte_size // prod(out.shape[:-1]))
        if stage.tile_m:
            tiles = geometry.tiles_m * _ceil_div(out.shape[-1], stage.tile_n)
    elif stage.causal != "none":
        if len(result) < _GROUPED_RANK or result[0] not in lhs or result[1] not in rhs:
            raise ModelingError("formula_invalid_causal_axes")
        queries, keys = out.shape[:2]
        if queries > keys:
            raise ModelingError("formula_invalid_causal_window")
        # Right-aligned query i has K-Q+i keys before it, plus itself for inclusive masks.
        valid = queries * (keys - queries + int(stage.causal == "inclusive")) + queries * (queries - 1) // 2
        elements = valid * prod(out.shape[2:])
        writeback = valid * (out.byte_size // (queries * keys))
        if stage.tile_m:
            # Per-query heads × keys tiles, with the last key tile predicated.
            end = keys + int(stage.causal == "inclusive")
            key_tiles = _tile_prefix(end, stage.tile_n) - _tile_prefix(end - queries, stage.tile_n)
            tiles = _ceil_div(prod(out.shape[2:]), stage.tile_m) * key_tiles
    elif stage.tile_m:
        if len(result) < _GEMM_RANK:
            raise ModelingError("formula_tile_requires_matrix")
        tiles = (prod(out.shape[:-2]) * _ceil_div(out.shape[-2], stage.tile_m)
                 * _ceil_div(out.shape[-1], stage.tile_n))
    return _Product(mode, _FMA_FLOPS * elements * reduction, writeback, elements, tiles, skew, group)


def _broadcasts(shape: tuple[int, ...], target: tuple[int, ...]) -> bool:
    return len(shape) <= len(target) and all(
        size == 1 or size == extent for size, extent in zip(shape, target[-len(shape):], strict=True)
    )


@dataclass(frozen=True, slots=True)
class _VectorWork:
    operations: int
    elements: int
    reductions: int = 0


def _quantize(kind: VectorKind, source: FormulaTensorSpec, out: FormulaTensorSpec, elements: int) -> _VectorWork:
    if out.dtype != kind.removeprefix("quantize_"):
        raise ModelingError(f"formula_quantization_dtype:{kind}:{out.dtype}")
    # Dynamic per-row FP8 or per-MX-group scale. The padding is storage, not math.
    width = source.shape[-1]
    groups_per_row = _ceil_div(width, _MX_GROUP) if kind != "quantize_fp8" else 1
    groups = elements // width * groups_per_row
    # abs + amax, then scale division. MX also extracts and rounds the power-of-two
    # exponent. Multiply by reciprocal scale, saturate at both endpoints and round.
    scale = groups if kind == "quantize_fp8" else groups * (1 + 1 + 1)
    absolute_max = elements + (elements - groups)
    convert = elements * (1 + 2 + 1)
    return _VectorWork(absolute_max + scale + convert, elements, groups)


def _vector(stage: VectorStage, sources: tuple[FormulaTensorSpec, ...],
            out: FormulaTensorSpec, elements: int) -> _VectorWork:
    src, *extra = sources
    kind, shape = stage.kind, src.shape
    if not -len(shape) <= stage.axis < len(shape):
        raise ModelingError(f"formula_invalid_axis:{stage.output}")
    axis = stage.axis % len(shape)
    width = shape[axis]
    rows = elements // width
    reduced_shape = shape[:axis] + shape[axis + 1:]
    if kind == "elementwise":
        if (not all(_broadcasts(t.shape, out.shape) for t in sources)
                or any(max((t.shape[-i] if len(t.shape) >= i else 1) for t in sources) != out.shape[-i]
                       for i in range(1, len(out.shape) + 1))):
            raise ModelingError(f"formula_invalid_broadcast:{stage.output}")
        count = out.num_elements if shape != out.shape else elements
        return _VectorWork(count * stage.ops_per_element, count)
    if kind == "silu_mul":
        if extra:
            valid = len(extra) == 1 and extra[0].shape == shape == out.shape
        else:
            valid = shape[:-1] == out.shape[:-1] and shape[-1] == 2 * out.shape[-1]
        if not valid:
            raise ModelingError(f"formula_invalid_silu_pair:{stage.output}")
        # gate / (1 + exp(-gate)) times up.
        count = elements if extra else elements // 2
        return _VectorWork(count * (1 + 1 + 1 + 1 + 1), count)
    if not all(_broadcasts(t.shape, shape) for t in extra):
        raise ModelingError(f"formula_invalid_broadcast:{stage.output}")
    if kind in ("reduce_sum", "reduce_max"):
        kept_shape = shape[:axis] + (1,) + shape[axis + 1:]
        if out.shape not in (reduced_shape or (1,), kept_shape) or len(extra) > int(kind == "reduce_sum"):
            raise ModelingError(f"formula_invalid_reduction:{stage.output}")
        # A weighted sum has one multiply per element before the row reduction.
        return _VectorWork(rows * (width - 1) + elements * len(extra), rows, rows)
    if kind == "topk":
        if extra or len(out.shape) != len(shape) or out.shape[:axis] + out.shape[axis + 1:] != reduced_shape:
            raise ModelingError(f"formula_invalid_topk:{stage.output}")
        k = out.shape[axis]
        if k > width:
            raise ModelingError(f"formula_invalid_topk:{k}>{width}")
        if stage.topk_method == "tournament":
            # A complete tree with sentinel leaves builds once, then replays
            # only the winner's path for each subsequent selection.
            depth = (width - 1).bit_length()
            comparisons = (1 << depth) - 1 + (k - 1) * depth
        else:
            # Repeated selection without replacement takes (N-1) + ... + (N-k).
            comparisons = k * (2 * width - k - 1) // 2
        return _VectorWork(rows * comparisons, rows * k, rows * k)
    if out.shape != shape:
        raise ModelingError(f"formula_vector_output_shape:{stage.output}")
    if kind == "rmsnorm" and len(extra) <= 1:
        # Square, sum, mean, epsilon, rsqrt, normalize, optional learned scale.
        norm = elements + rows * (width - 1) + rows * (1 + 1 + 1)
        return _VectorWork(norm + elements * (1 + len(extra)), elements, rows)
    if kind == "layernorm" and len(extra) <= 2:
        # Center first, then the same second moment as RMSNorm. Optional gamma/beta.
        center = rows * (width - 1) + rows + elements
        variance = elements + rows * (width - 1) + rows * (1 + 1 + 1)
        return _VectorWork(center + variance + elements * (1 + len(extra)), elements, 2 * rows)
    if kind == "softmax" and not extra:
        # Max/subtract, exponential, sum and divide.
        return _VectorWork(2 * rows * (width - 1) + elements * (1 + 1 + 1), elements, 2 * rows)
    if kind == "dequantize" and len(extra) <= 2:
        return _VectorWork(elements * (1 + int(len(extra) == 2)), elements)
    if kind in ("quantize_fp8", "quantize_mxfp4", "quantize_mxfp8") and not extra and axis == len(shape) - 1:
        return _quantize(kind, src, out, elements)
    raise ModelingError(f"formula_invalid_vector_inputs:{stage.output}:{kind}")


@dataclass(frozen=True, slots=True)
class FormulaKernelSpec:
    """Explicit work or the result of a validated symbolic graph, on one die."""

    name: str
    equations: tuple[str, ...]
    inputs: tuple[FormulaTensorSpec, ...] = ()
    outputs: tuple[FormulaTensorSpec, ...] = ()
    weights: tuple[FormulaTensorSpec, ...] = ()
    matrix_flops: tuple[tuple[ComputePrecision, float], ...] = ()
    vector_ops_fp32: float = 0.0
    atomic_ops: tuple[LogicalOpNode, ...] = ()
    fixpipe_bytes: float = 0.0
    mte2_bytes: float = 0.0
    mte3_bytes: float = 0.0
    link_bytes: float = 0.0
    l2_bytes: float = 0.0
    num_aic_tiles: int = 0
    num_aiv_tiles: int = 0
    cross_core_barriers: int = 0
    load_skew_ratio: float = 1.0
    sram_bytes_required: int = 0
    sram_verified: bool = True
    spill_on_sram_overflow: bool = True
    die_sram_capacity_bytes: Slot[int] = EMPTY_SLOT
    intermediates: tuple[FormulaTensorSpec, ...] = ()
    row_reduction: int = 0
    link_tier: FormulaLinkTier = "d2d_intra_node"
    stages: tuple[FormulaStage, ...] = ()

    def __post_init__(self) -> None:
        if self.link_tier not in LINK_TIERS:
            raise ModelingError(f"formula_invalid_link_tier:{self.link_tier}")
        if not self.name.strip() or not self.equations or not all(eq.strip() for eq in self.equations):
            raise ModelingError("formula_equations_required")
        operands = (*self.inputs, *self.weights, *self.outputs, *self.intermediates)
        if len({t.name for t in operands}) != len(operands):
            raise ModelingError(f"formula_duplicate_operand:{self.name}")
        amounts = (self.vector_ops_fp32, self.fixpipe_bytes, self.mte2_bytes, self.mte3_bytes,
                   self.l2_bytes, self.link_bytes, self.load_skew_ratio)
        if not all(_valid_work(value) for value in amounts) or self.load_skew_ratio < 1 or any(
            not dtype.strip() or not _valid_work(work) for dtype, work in self.matrix_flops
        ):
            raise ModelingError(f"formula_invalid_work:{self.name}")
        if not all(_count(n) for n in (
            self.num_aic_tiles, self.num_aiv_tiles, self.cross_core_barriers, self.row_reduction,
            self.sram_bytes_required, *self.die_sram_capacity_bytes.entries,
        )) or type(self.sram_verified) is not bool or type(self.spill_on_sram_overflow) is not bool:
            raise ModelingError(f"formula_invalid_schedule:{self.name}")

    def resolved_abi_signature(self) -> str:
        groups = tuple(tuple(t.signature() for t in group) for group in (
            self.inputs, self.weights, self.outputs, self.intermediates,
        ))
        work = tuple((precision, float(count)) for precision, count in self.matrix_flops)
        pipes = (self.fixpipe_bytes, self.mte2_bytes, self.mte3_bytes, self.l2_bytes, self.link_bytes, self.link_tier)
        schedule = (self.num_aic_tiles, self.num_aiv_tiles, self.cross_core_barriers, self.load_skew_ratio,
                    self.sram_bytes_required, self.sram_verified, self.spill_on_sram_overflow,
                    self.die_sram_capacity_bytes.entries, self.row_reduction)
        stages = tuple(
            (s.einsum, s.inputs, s.output, s.precision, s.accumulator_dtype, s.epilogue, s.causal, s.tile_m,
             s.tile_n, s.active_groups, s.expert_token_distribution) if isinstance(s, ContractionStage)
            else (s.kind, s.inputs, s.output, s.axis, s.ops_per_element, s.tile_elements, s.topk_method)
            for s in self.stages
        )
        digest = canonical_sha256((
            self.name, self.equations, groups, work, float(self.vector_ops_fp32), self.atomic_ops, pipes, schedule, stages,
        ))
        return f"formula:{self.name}:{digest}"

    @classmethod
    def from_math(
        cls, name: str, *, inputs: tuple[FormulaTensorSpec, ...], outputs: tuple[FormulaTensorSpec, ...],
        stages: tuple[FormulaStage, ...], weights: tuple[FormulaTensorSpec, ...] = (),
        intermediates: tuple[FormulaTensorSpec, ...] = (), sram_working_set_bytes: int = 0,
        die_sram_capacity_bytes: int | UnsetType = UNSET, sram_verified: bool = True,
        spill_on_sram_overflow: bool = True, cross_core_barriers: int = 0, load_skew_ratio: float = 1.0,
        num_aic_tiles: int = 0, num_aiv_tiles: int = 0, link_bytes: float = 0.0,
        link_tier: FormulaLinkTier = "d2d_intra_node",
        mte2_bytes: float = 0.0, mte3_bytes: float = 0.0, l2_traffic_bytes: float = 0.0,
    ) -> FormulaKernelSpec:
        """Compose ordered, single-assignment mathematical stages and charge external tensors once."""
        declarations = (*inputs, *weights, *outputs, *intermediates)
        tensors = {t.name: t for t in declarations}
        if len(tensors) != len(declarations):
            raise ModelingError(f"formula_duplicate_operand:{name}")
        if not stages or not outputs:
            raise ModelingError("formula_stages_and_outputs_required")
        if (not _valid_work(load_skew_ratio) or load_skew_ratio < 1
                or not _count(sram_working_set_bytes) or not _count(num_aic_tiles) or not _count(num_aiv_tiles)):
            raise ModelingError(f"formula_invalid_schedule:{name}")
        available = {t.name for t in (*inputs, *weights)}
        produced = {t.name for t in (*outputs, *intermediates)}
        remaining = {operand: i for i, stage in enumerate(stages) for operand in stage.inputs}
        unused = (available | {t.name for t in intermediates}) - remaining.keys()
        if unused:
            raise ModelingError(f"formula_unused_operands:{sorted(unused)}")
        live: dict[str, int] = {}
        internal = {t.name for t in intermediates}
        active_elements = {t.name: t.num_elements for t in (*inputs, *weights)}
        sparse_rows: dict[str, int] = {}
        group_masks: dict[str, tuple[int, ...]] = {}

        def record_rows(tensor: FormulaTensorSpec, count: int) -> None:
            if (tensor.accessed_rows.value_or(count) != count
                    or (tensor.name in sparse_rows and sparse_rows[tensor.name] != count)):
                raise ModelingError(f"formula_inconsistent_grouped_access:{tensor.name}")
            sparse_rows[tensor.name] = count

        def accessed(tensor: FormulaTensorSpec) -> FormulaTensorSpec:
            if tensor.name not in sparse_rows or sparse_rows[tensor.name] == prod(tensor.shape[:-1]):
                return tensor
            return replace(tensor, accessed_rows=Slot.of(sparse_rows[tensor.name]))

        matrix: defaultdict[ComputePrecision, int] = defaultdict(int)
        equations: list[str] = []
        vector = fixpipe = reductions = aic_tiles = aiv_tiles = peak = 0
        for index, stage in enumerate(stages):
            if stage.output not in produced or stage.output in available:
                raise ModelingError(f"formula_invalid_producer:{stage.output}")
            if not available.issuperset(stage.inputs):
                raise ModelingError(f"formula_unavailable_operand:{stage.inputs}")
            out = tensors[stage.output]
            sources = tuple(tensors[key] for key in stage.inputs)
            if isinstance(stage, ContractionStage):
                product = _contraction(stage, sources[0], sources[1], out)
                mode = product.precision
                matrix[mode] += product.flops
                fixpipe += product.fixpipe
                aic_tiles += product.tiles
                load_skew_ratio = max(load_skew_ratio, product.skew)
                active_elements[out.name] = product.elements
                if product.group.present:
                    group = product.group.value
                    weight = sources[1]
                    mask = tuple(i for i, n in enumerate(stage.expert_token_distribution) if n)
                    if weight.name in group_masks and group_masks[weight.name] != mask:
                        raise ModelingError(f"formula_inconsistent_expert_set:{weight.name}")
                    group_masks[weight.name] = mask
                    record_rows(sources[0], group.total_rows)
                    record_rows(weight, group.active * weight.shape[-2])
                    record_rows(out, group.total_rows)
                equations.append(f"{out.name} = einsum({stage.einsum}, {', '.join(stage.inputs)})"
                                 f" [{mode}, {stage.accumulator_dtype}, {stage.epilogue}, {stage.causal}]")
            else:
                work = _vector(stage, sources, out, active_elements[stage.inputs[0]])
                active_elements[out.name] = work.elements
                if sources[0].name in sparse_rows and work.elements % out.shape[-1] == 0:
                    record_rows(out, work.elements // out.shape[-1])
                vector += work.operations
                reductions += work.reductions
                if stage.tile_elements:
                    aiv_tiles += _ceil_div(active_elements[stage.inputs[0]], stage.tile_elements)
                equations.append(f"{out.name} = {stage.kind}({', '.join(stage.inputs)}, axis={stage.axis})")
            available.add(out.name)
            if out.name in internal:
                live[out.name] = accessed(out).accessed_bytes
            peak = max(peak, sum(live.values()))
            for key in stage.inputs:
                if key in live and remaining[key] == index:
                    del live[key]
        if not produced.issubset(available):
            raise ModelingError(f"formula_missing_producer:{sorted(produced - available)}")
        capacity: Slot[int] = EMPTY_SLOT if isinstance(die_sram_capacity_bytes, UnsetType) else Slot.of(die_sram_capacity_bytes)
        required = sram_working_set_bytes or (peak if not sram_verified or capacity.present else 0)
        spill = capacity.present and required > capacity.value
        if spill and not spill_on_sram_overflow:
            raise ModelingError(f"formula_sram_overflow:{required}>{capacity.value}")
        return cls(
            name, tuple(equations), tuple(map(accessed, inputs)), tuple(map(accessed, outputs)),
            tuple(map(accessed, weights)), stages=stages,
            matrix_flops=tuple(matrix.items()), vector_ops_fp32=vector, fixpipe_bytes=fixpipe,
            num_aic_tiles=num_aic_tiles or aic_tiles, num_aiv_tiles=num_aiv_tiles or aiv_tiles,
            cross_core_barriers=cross_core_barriers, load_skew_ratio=load_skew_ratio,
            intermediates=tuple(replace(accessed(t), hbm_resident=spill) for t in intermediates),
            sram_bytes_required=required, sram_verified=sram_verified, die_sram_capacity_bytes=capacity,
            spill_on_sram_overflow=spill_on_sram_overflow, row_reduction=reductions,
            mte2_bytes=mte2_bytes, mte3_bytes=mte3_bytes, link_bytes=link_bytes, link_tier=link_tier,
            l2_bytes=l2_traffic_bytes,
        )


build_formula_kernel_from_math = FormulaKernelSpec.from_math
