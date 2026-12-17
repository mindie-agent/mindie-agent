# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strict JSON boundary for explicit work ledgers and ordered symbolic formula stages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypeVar

from mindie_agent.sim.explain import RenderFormat
from mindie_agent.sim.ir.leaf_program import ComputePrecision
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.modeling import (
    ContractionStage,
    FormulaKernelSpec,
    FormulaStage,
    FormulaTensorSpec,
    RooflineScorecard,
    VectorStage,
    evaluate_formula_kernel,
    score_measured_kernel,
)
from mindie_agent.sim.modeling.formula_math import LINK_TIERS, VECTOR_KINDS, formula_precision
from mindie_agent.sim.schema.json_wire import parse_json, wire_array, wire_mapping
from mindie_agent.sim.spec.overrides import UNSET, UnsetType

from .inputs import CliUsageError, load_cli_json
from .parser import SimCliArgs
from .render import format_json_document

_T = TypeVar("_T", bound=str)
_COMMON = frozenset({
    "name", "inputs", "weights", "outputs", "num_aic_tiles", "num_aiv_tiles", "cross_core_barriers",
    "load_skew_ratio", "link_bytes", "link_tier", "mte2_bytes", "mte3_bytes", "l2_bytes",
})
_MATH = _COMMON | {
    "stages", "intermediates", "sram_working_set_bytes", "die_sram_capacity_bytes",
    "sram_verified", "spill_on_sram_overflow",
}
_EXPLICIT = _COMMON | {"equations", "matrix_flops", "vector_ops_fp32", "fixpipe_bytes"}
_CONTRACTION = frozenset({
    "kind", "inputs", "output", "einsum", "precision", "accumulator_dtype", "epilogue", "causal",
    "tile_m", "tile_n", "active_groups", "expert_token_distribution",
})
_VECTOR = frozenset({"kind", "inputs", "output", "axis", "ops_per_element", "tile_elements", "topk_method"})
_TENSOR = frozenset({"name", "shape", "dtype", "hbm_resident", "port", "version"})
_ARITY = 2


def _check(data: JsonObject, allowed: frozenset[str], *required: str) -> None:
    unknown, missing = data.keys() - allowed, set(required) - data.keys()
    if unknown or missing:
        raise CliUsageError(f"Invalid formula fields. Unknown {sorted(unknown)}, missing {sorted(missing)}.")


def _text(value: JsonValue, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CliUsageError(f"{key} requires nonempty text")
    return value


def _integer(value: JsonValue, key: str) -> int:
    if type(value) is not int:
        raise CliUsageError(f"{key} requires an integer")
    return value


def _number(value: JsonValue, key: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise CliUsageError(f"{key} requires a number")
    return float(value)


def _optional(data: JsonObject, key: str, default: JsonValue) -> JsonValue:
    if key not in data:
        return default
    return data[key]


def _count(data: JsonObject, key: str, default: int = 0) -> int:
    return _integer(_optional(data, key, default), key)


def _amount(data: JsonObject, key: str, default: float = 0.0) -> float:
    return _number(_optional(data, key, default), key)


def _flag(data: JsonObject, key: str) -> bool:
    flag = _optional(data, key, True)
    if not isinstance(flag, bool):
        raise CliUsageError(f"{key} requires a boolean")
    return flag


def _items(data: JsonObject, key: str) -> Sequence[JsonValue]:
    return wire_array(_optional(data, key, []), f"Expected an array for {key}")


def _choice(value: JsonValue, key: str, choices: tuple[_T, ...]) -> _T:
    for item in choices:
        if value == item:
            return item
    raise CliUsageError(f"Invalid {key}. Choose one of {', '.join(choices)}")


def _tensors(data: JsonObject, key: str) -> tuple[FormulaTensorSpec, ...]:
    result: list[FormulaTensorSpec] = []
    for item in _items(data, key):
        tensor = wire_mapping(item, f"Expected tensor declaration in {key}")
        _check(tensor, _TENSOR, "name", "shape", "dtype")
        result.append(FormulaTensorSpec(
            _text(tensor["name"], "name"), tuple(_integer(n, "shape") for n in _items(tensor, "shape")),
            _text(tensor["dtype"], "dtype"), _flag(tensor, "hbm_resident"),
            _text(tensor["port"], "port") if "port" in tensor else "", _count(tensor, "version"),
        ))
    return tuple(result)


def _mode(value: JsonValue) -> ComputePrecision:
    return formula_precision(_text(value, "precision"))


def _stage(value: JsonValue) -> FormulaStage:
    data = wire_mapping(value, "Expected a mathematical stage")
    contraction = "einsum" in data
    _check(data, _CONTRACTION if contraction else _VECTOR, "inputs", "output")
    inputs = tuple(_text(item, "inputs") for item in _items(data, "inputs"))
    output = _text(data["output"], "output")
    if contraction:
        if len(inputs) != _ARITY or _optional(data, "kind", "einsum") not in ("einsum", "contraction"):
            raise CliUsageError("An einsum requires two inputs and a contraction kind")
        precision = _optional(data, "precision", "auto")
        accumulator: tuple[Literal["fp32", "int32", "auto"], ...] = ("fp32", "int32", "auto")
        mask: tuple[Literal["none", "exclusive", "inclusive"], ...] = ("none", "exclusive", "inclusive")
        epilogue: tuple[Literal["none", "relu"], ...] = ("none", "relu")
        return ContractionStage(
            inputs=(inputs[0], inputs[1]), output=output, einsum=_text(data["einsum"], "einsum"),
            precision="auto" if precision == "auto" else _mode(precision),
            accumulator_dtype=_choice(_optional(data, "accumulator_dtype", "auto"), "accumulator_dtype", accumulator),
            causal=_choice(_optional(data, "causal", "none"), "causal", mask),
            epilogue=_choice(_optional(data, "epilogue", "none"), "epilogue", epilogue),
            tile_m=_count(data, "tile_m"), tile_n=_count(data, "tile_n"),
            active_groups=_count(data, "active_groups"),
            expert_token_distribution=tuple(_integer(n, "expert_token_distribution")
                                            for n in _items(data, "expert_token_distribution")),
        )
    methods: tuple[Literal["repeated_max", "tournament"], ...] = ("repeated_max", "tournament")
    return VectorStage(
        topk_method=_choice(_optional(data, "topk_method", "repeated_max"), "topk_method", methods),
        kind=_choice(_optional(data, "kind", ""), "kind", VECTOR_KINDS), inputs=inputs, output=output,
        axis=_count(data, "axis", -1), ops_per_element=_count(data, "ops_per_element", 1),
        tile_elements=_count(data, "tile_elements"),
    )


def _matrix_work(value: JsonValue) -> tuple[ComputePrecision, float]:
    pair = wire_array(value, "matrix_flops expects [precision, FLOPs] pairs")
    if len(pair) != _ARITY:
        raise CliUsageError("matrix_flops expects [precision, FLOPs] pairs")
    return _mode(pair[0]), _number(pair[1], "matrix_flops")


def decode_formula(document: JsonValue) -> FormulaKernelSpec:
    """Select exactly one producer. Supplying derived counts alongside stages is an error."""
    data = wire_mapping(document, "Expected one formula object")
    symbolic = "stages" in data
    _check(data, _MATH if symbolic else _EXPLICIT, "name", "stages" if symbolic else "equations")
    name = _text(data["name"], "name")
    inputs, weights, outputs = (_tensors(data, key) for key in ("inputs", "weights", "outputs"))
    tier = _choice(_optional(data, "link_tier", "d2d_intra_node"), "link_tier", LINK_TIERS)
    if symbolic:
        capacity: int | UnsetType = (_count(data, "die_sram_capacity_bytes")
                                     if "die_sram_capacity_bytes" in data else UNSET)
        return FormulaKernelSpec.from_math(
            name, inputs=inputs, outputs=outputs, weights=weights, intermediates=_tensors(data, "intermediates"),
            stages=tuple(_stage(item) for item in _items(data, "stages")),
            sram_working_set_bytes=_count(data, "sram_working_set_bytes"), die_sram_capacity_bytes=capacity,
            sram_verified=_flag(data, "sram_verified"), spill_on_sram_overflow=_flag(data, "spill_on_sram_overflow"),
            num_aic_tiles=_count(data, "num_aic_tiles"), num_aiv_tiles=_count(data, "num_aiv_tiles"),
            cross_core_barriers=_count(data, "cross_core_barriers"), load_skew_ratio=_amount(data, "load_skew_ratio", 1),
            link_bytes=_amount(data, "link_bytes"), link_tier=tier, l2_traffic_bytes=_amount(data, "l2_bytes"),
            mte2_bytes=_amount(data, "mte2_bytes"), mte3_bytes=_amount(data, "mte3_bytes"),
        )
    return FormulaKernelSpec(
        name, tuple(_text(item, "equations") for item in _items(data, "equations")),
        inputs=inputs, outputs=outputs, weights=weights,
        matrix_flops=tuple(_matrix_work(item) for item in _items(data, "matrix_flops")),
        vector_ops_fp32=_amount(data, "vector_ops_fp32"), fixpipe_bytes=_amount(data, "fixpipe_bytes"),
        num_aic_tiles=_count(data, "num_aic_tiles"), num_aiv_tiles=_count(data, "num_aiv_tiles"),
        cross_core_barriers=_count(data, "cross_core_barriers"), load_skew_ratio=_amount(data, "load_skew_ratio", 1),
        link_bytes=_amount(data, "link_bytes"), link_tier=tier, l2_bytes=_amount(data, "l2_bytes"),
        mte2_bytes=_amount(data, "mte2_bytes"), mte3_bytes=_amount(data, "mte3_bytes"),
    )


def formula_score(args: SimCliArgs) -> RooflineScorecard:
    if not args.hardware:
        raise CliUsageError("formula-score requires --hardware")
    raw = args.formula_json
    document = parse_json(raw) if raw.lstrip().startswith("{") else load_cli_json(raw)
    result = evaluate_formula_kernel(decode_formula(document), args.hardware)
    measured: float | UnsetType = UNSET if args.measured_us == "unmeasured" else args.measured_us
    return score_measured_kernel(result, measured, tier=args.tier)


def render_scorecard(card: RooflineScorecard, fmt: RenderFormat) -> str:
    if fmt == "json":
        return format_json_document(card.to_dict())
    lines = [
        f"{card.name} on {card.sku}  |  {card.verdict} ({card.tier})",
        f"L* {card.l_star_us:.3f} us  |  projected {card.projected_us:.3f} us  |  {card.regime}",
        f"Cube {card.cube_floor_us:.3f}  FIX {card.fixpipe_floor_us:.3f}  Vector {card.vector_floor_us:.3f}  "
        f"HBM {card.hbm_floor_us:.3f} (R {card.hbm_read_us:.3f}, W {card.hbm_write_us:.3f}) us",
        f"MTE2 {card.mte2_floor_us:.3f}  MTE3 {card.mte3_floor_us:.3f}  L2 {card.l2_floor_us:.3f}  "
        f"link {card.link_floor_us:.3f}  launch {card.launch_floor_us:.3f} us",
        f"HBM {card.compulsory_hbm_bytes:,} B  |  AI {card.arithmetic_intensity_flops_per_byte:.2f}  "
        f"ridge {card.ridge_point_flops_per_byte:.2f} FLOP/B  |  MFU ceiling {card.theoretical_max_mfu:.2%}",
    ]
    if card.measured_us.present:
        lines.append(f"Measured {card.measured_us.value:.3f} us  |  MFU {card.mfu.value:.2%}  "
                     f"MBU {card.mbu.value:.2%}  |  {card.achieved_tflops.value:.2f} TFLOP/s  "
                     f"{card.achieved_hbm_gbps.value:.2f} GB/s")
    lines.extend((card.diagnosis, *card.diagnostics))
    if fmt == "md":
        return "### " + lines[0] + "\n\n" + "\n".join(f"- {line}" for line in lines[1:])
    return "\n".join(lines)
