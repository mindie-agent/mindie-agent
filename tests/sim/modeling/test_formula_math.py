# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent shape, count, provenance and capacity checks for the symbolic builder."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.api import (
    ContractionStage,
    FormulaKernelSpec,
    FormulaPrecision,
    FormulaTensorSpec,
    VectorKind,
    VectorStage,
    build_formula_kernel_from_math,
    evaluate_formula_kernel,
)
from mindie_agent.sim.schema.common import ModelingError

pytestmark = pytest.mark.tier0
_SKU = "Ascend950DT_9582"
T = FormulaTensorSpec


@pytest.mark.parametrize(("dtype", "row_bytes"), (
    ("fp4", 17), ("int4", 17), ("mxfp4", 34), ("mxfp8", 66), ("int8", 33), ("fp8", 33),
    ("bf16", 66), ("fp16", 66), ("fp32", 132), ("int32", 132), ("int64", 264),
))
def test_row_packing_includes_scales_and_every_tail(dtype: str, row_bytes: int) -> None:
    assert T("packed", (2, 3, 33), dtype).byte_size == 6 * row_bytes


def test_batched_einsum_contracts_multiple_axes_and_keeps_external_result() -> None:
    spec = build_formula_kernel_from_math(
        "two axes", inputs=(T("x", (2, 5, 11, 7), "fp8"),), weights=(T("w", (2, 7, 9, 11), "fp4"),),
        outputs=(T("score", (2, 5, 9), "fp32"), T("maximum", (2, 5), "fp32")),
        stages=(ContractionStage(("x", "w"), "score", " bmkl, blnk -> bmn ", tile_m=4, tile_n=8),
                VectorStage("reduce_max", ("score",), "maximum", tile_elements=16)),
    )
    assert spec.matrix_flops == (("fp8_e4m3", 2 * 2 * 5 * 9 * 11 * 7),)
    assert spec.vector_ops_fp32 == 2 * 5 * (9 - 1)
    assert spec.fixpipe_bytes == 2 * 5 * 9 * 4
    assert spec.num_aic_tiles == 2 * 2 * 2 and spec.num_aiv_tiles == 6
    result = evaluate_formula_kernel(spec, _SKU)
    assert result.read_bytes == 2 * 5 * 11 * 7 + 2 * 7 * 9 * 6
    assert result.write_bytes == 2 * 5 * (9 + 1) * 4
    assert not result.spill_bytes
    assert hash(spec) == hash(replace(spec))


@pytest.mark.parametrize(("precision", "mode", "output"), (
    ("fp4", "fp4_e2m1", "bf16"), ("fp8", "fp8_e4m3", "fp32"), ("bf16", "bf16", "bf16"),
    ("fp16", "fp16", "fp16"), ("fp32", "fp32", "fp32"), ("int8", "int8", "int32"),
))
def test_cube_precision_and_epilogue_bytes(precision: FormulaPrecision, mode: str, output: str) -> None:
    stage = ContractionStage(("a", "b"), "c", "mk,nk->mn", precision=precision,
                             accumulator_dtype="int32" if precision == "int8" else "fp32")
    spec = FormulaKernelSpec.from_math(
        "convert", inputs=(T("a", (13, 7), precision), T("b", (17, 7), precision)),
        outputs=(T("c", (13, 17), output),), stages=(stage,),
    )
    assert spec.matrix_flops == ((mode, 2 * 13 * 7 * 17),)
    assert spec.fixpipe_bytes == 13 * 17 * (4 if output in ("fp32", "int32") else 2)
    result = evaluate_formula_kernel(spec, _SKU)
    assert result.cube_precision == mode and result.cube_us > 0 and result.fixpipe_us > 0


def _grouped(*, padded: bool, counts: tuple[int, ...] = (), active: int = 0) -> FormulaKernelSpec:
    prefix = (5, 10) if padded else (12,)
    return FormulaKernelSpec.from_math(
        "ragged", inputs=(T("tokens", (*prefix, 17), "mxfp8"),),
        weights=(T("experts", (5, 7, 17), "mxfp4"),), outputs=(T("z", (*prefix, 7), "bf16"),),
        stages=(ContractionStage(("tokens", "experts"), "z", "emk,enk->emn" if padded else "mk,enk->mn",
                                 tile_m=4, tile_n=4, active_groups=active, expert_token_distribution=counts),),
    )


def test_ragged_and_packed_accesses_keep_the_declared_inventory() -> None:
    routes = (2, 0, 1, 9, 0)
    for padded in (True, False):
        spec = _grouped(padded=padded, counts=routes)
        assert spec.weights[0].shape == (5, 7, 17)
        assert spec.matrix_flops == (("mxfp8", 2 * 12 * 7 * 17),)
        assert spec.fixpipe_bytes == 12 * 7 * 2 and spec.load_skew_ratio == 9 / 4
        assert spec.num_aic_tiles == (1 + 0 + 1 + 3 + 0) * 2
        result = evaluate_formula_kernel(spec, _SKU)
        assert result.read_bytes == 12 * 33 + 3 * 7 * 17
        assert result.write_bytes == 12 * 7 * 2
        other = _grouped(padded=padded, counts=tuple(reversed(routes)))
        assert other.resolved_abi_signature() != spec.resolved_abi_signature()


def test_grouped_uniform_counts_are_derived_from_a_packed_or_padded_axis() -> None:
    packed = _grouped(padded=False, active=3)
    padded = _grouped(padded=True, active=3)
    assert packed.num_aic_tiles == 3 * 2 and padded.num_aic_tiles == 3 * 3 * 2
    assert packed.matrix_flops[0][1] == 2 * 12 * 7 * 17
    assert padded.matrix_flops[0][1] == 2 * 30 * 7 * 17
    assert packed.load_skew_ratio == padded.load_skew_ratio == 1


@pytest.mark.parametrize(("padded", "counts", "active"), (
    (False, (), 5), (False, (3, 4, 6), 0), (False, (4, 4, 4), 2),
    (True, (11, 1), 0), (True, (0, 0), 0), (True, (1, 1, 1, 1, 1, 1), 0),
    (True, (), 6), (True, (-1,), 0), (False, (12, 0), -1),
))
def test_invalid_expert_distributions_fail_closed(padded: bool, counts: tuple[int, ...], active: int) -> None:
    with pytest.raises(ModelingError):
        _grouped(padded=padded, counts=counts, active=active)


@pytest.mark.parametrize(("kind", "out_dtype", "width", "ops", "reductions"), (
    ("rmsnorm", "fp32", 5, 5 + 4 + 3 + 5, 1),
    ("layernorm", "fp32", 5, 4 + 1 + 5 + 5 + 4 + 3 + 5, 2),
    ("softmax", "fp32", 5, 4 + 5 + 5 + 4 + 5, 2),
    ("topk", "fp32", 3, 4 + 3 + 2, 3),
    ("quantize_mxfp8", "mxfp8", 5, 5 + 4 + 3 + 4 * 5, 1),
    ("quantize_mxfp4", "mxfp4", 5, 5 + 4 + 3 + 4 * 5, 1),
    ("quantize_fp8", "fp8", 5, 5 + 4 + 1 + 4 * 5, 1),
    ("dequantize", "fp32", 5, 5, 0),
    ("reduce_sum", "fp32", 1, 4, 1), ("reduce_max", "fp32", 1, 4, 1),
    ("elementwise", "fp32", 5, 5, 0),
))
def test_row_algebra(kind: VectorKind, out_dtype: str, width: int, ops: int, reductions: int) -> None:
    spec = FormulaKernelSpec.from_math(
        "row", inputs=(T("x", (7, 5), "mxfp4" if kind == "dequantize" else "bf16"),),
        outputs=(T("y", (7, width), out_dtype),), stages=(VectorStage(kind, ("x",), "y"),),
    )
    assert spec.vector_ops_fp32 == 7 * ops and spec.row_reduction == 7 * reductions
    assert not spec.matrix_flops and spec.fixpipe_bytes == 0


def test_packed_and_split_silu_and_mx_quantization_share_math() -> None:
    for operands in ((T("both", (4, 66), "bf16"),), (T("gate", (4, 33), "bf16"), T("up", (4, 33), "bf16"))):
        spec = FormulaKernelSpec.from_math(
            "silu", inputs=operands, intermediates=(T("product", (4, 33), "fp32"),),
            outputs=(T("y", (4, 33), "mxfp4"),),
            stages=(VectorStage("silu_mul", tuple(x.name for x in operands), "product"),
                    VectorStage("quantize_mxfp4", ("product",), "y")),
        )
        assert spec.row_reduction == 4 * 2
        assert spec.vector_ops_fp32 == 4 * (5 * 33 + 33 + (33 - 2) + 3 * 2 + 4 * 33)
        assert spec.outputs[0].byte_size == 4 * 2 * 17


def test_graph_rejects_undefined_duplicate_unused_and_missing_values() -> None:
    x, z, y = (T(name, (7, 9), "bf16") for name in "xzy")
    a = VectorStage("rmsnorm", ("x",), "z")
    b = VectorStage("elementwise", ("z",), "y")
    for stages in ((b, a), (a, a, b), (b,), (a, replace(b, output="x")), (a, replace(b, inputs=("x",)))):
        with pytest.raises(ModelingError):
            FormulaKernelSpec.from_math("bad", inputs=(x,), intermediates=(z,), outputs=(y,), stages=stages)
    with pytest.raises(ModelingError, match="duplicate_operand"):
        FormulaKernelSpec.from_math("bad", inputs=(x,), outputs=(x,), stages=(a,))
    with pytest.raises(ModelingError, match="missing_producer"):
        FormulaKernelSpec.from_math("bad", inputs=(x,), outputs=(z, y), stages=(a,))


@pytest.mark.parametrize("equation", (
    "mm,nk->mn", "mk,nk->mm", "mk,nk", "mk,nk->mnz", "mk,nk->mn()", "mk,,nk->mn", "mk,n->mn",
    "mk,nk->nm", "mk,nk->mn->nk", "mk,nk,k->mn",
))
def test_einsum_shape_and_grammar_are_checked(equation: str) -> None:
    with pytest.raises(ModelingError, match="einsum"):
        FormulaKernelSpec.from_math(
            "invalid", inputs=(T("a", (3, 7), "fp8"), T("b", (5, 7), "fp8")), outputs=(T("c", (3, 5), "bf16"),),
            stages=(ContractionStage(("a", "b"), "c", equation),),
        )


def test_precision_axis_tile_and_signature_guards() -> None:
    with pytest.raises(ModelingError, match="accumulator"):
        FormulaKernelSpec.from_math(
            "invalid", inputs=(T("a", (3, 7), "int8"), T("b", (5, 7), "int8")), outputs=(T("c", (3, 5), "fp32"),),
            stages=(ContractionStage(("a", "b"), "c", "mk,nk->mn", accumulator_dtype="fp32"),),
        )
    with pytest.raises(ModelingError, match="tile"):
        ContractionStage(("a", "b"), "c", "mk,nk->mn", tile_m=8)
    spec = _grouped(padded=False, active=3)
    with pytest.raises(ModelingError, match="schedule"):
        replace(spec, cross_core_barriers=True)
    with pytest.raises(ModelingError, match="work"):
        replace(spec, load_skew_ratio=0.99)
    for bad_stage in (
        VectorStage("topk", ("x",), "y"), VectorStage("elementwise", ("x",), "y"),
        VectorStage("reduce_sum", ("x",), "y", axis=-3), VectorStage("silu_mul", ("x",), "y"),
        VectorStage("quantize_mxfp4", ("x",), "y"),
    ):
        with pytest.raises(ModelingError):
            FormulaKernelSpec.from_math("bad", inputs=(T("x", (3, 4), "fp32"),),
                                        outputs=(T("y", (3, 5), "bf16"),), stages=(bad_stage,))


def test_declared_sram_tile_and_runtime_overflow_are_separate_from_logical_volume() -> None:
    shape = (4096, 8192)
    spec = FormulaKernelSpec.from_math(
        "resident", inputs=(T("x", shape, "bf16"),), intermediates=(T("t", shape, "bf16"),),
        outputs=(T("y", shape, "bf16"),), stages=(VectorStage("rmsnorm", ("x",), "t"),
                                                 VectorStage("elementwise", ("t",), "y")),
        sram_working_set_bytes=4096,
    )
    fitting = evaluate_formula_kernel(spec, _SKU)
    assert fitting.spill_bytes == 0
    excessive = replace(spec, sram_bytes_required=128 * 1024**2)
    spilled = evaluate_formula_kernel(excessive, _SKU)
    assert spilled.spill_bytes == 2 * 4096 * 8192
    assert spilled.read_bytes == spilled.write_bytes == 2 * fitting.read_bytes
    assert "Spilled t" in spilled.diagnostics[0]
    with pytest.raises(ModelingError, match="overflow"):
        evaluate_formula_kernel(replace(excessive, spill_on_sram_overflow=False), _SKU)


@pytest.mark.parametrize(("storage", "mode"), (("mx_fp4", "mxfp4"), ("mxfp8_e4m3", "mxfp8")))
def test_scalar_inner_product_uses_one_output_and_resolves_storage_aliases(storage: str, mode: str) -> None:
    spec = FormulaKernelSpec.from_math(
        "dot", inputs=(T("x", (65,), storage), T("w", (65,), storage)), outputs=(T("y", (1,), "fp32"),),
        stages=(ContractionStage(("x", "w"), "y", "i,i->"),),
    )
    assert spec.matrix_flops == ((mode, 130),)
    assert spec.fixpipe_bytes == 4
    assert evaluate_formula_kernel(spec, _SKU).cube_precision == mode


def test_shared_weights_cannot_change_expert_set_in_a_fused_declaration() -> None:
    with pytest.raises(ModelingError, match="inconsistent_expert_set"):
        FormulaKernelSpec.from_math(
            "overlapping", inputs=(T("x", (4, 2), "fp8"),), weights=(T("w", (3, 2, 2), "fp8"),),
            outputs=(T("y", (4, 2), "fp32"), T("z", (4, 2), "fp32")),
            stages=(ContractionStage(("x", "w"), "y", "mk,enk->mn", expert_token_distribution=(2, 2, 0)),
                    ContractionStage(("x", "w"), "z", "mk,enk->mn", expert_token_distribution=(0, 2, 2))),
        )
