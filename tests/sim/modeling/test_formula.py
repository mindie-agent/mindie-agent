# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Independent arithmetic and byte ledgers for unbound operator projections."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.hub.hardware_env import _ascend_hardware
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling.formula import (
    FormulaKernelSpec,
    FormulaTensorSpec,
    evaluate_formula_kernel,
)
from mindie_agent.sim.primitives.loader import load_primitives

pytestmark = pytest.mark.tier0
_A5 = "Ascend950DT_9582"
_A5_HW = _ascend_hardware(_A5, "")


@pytest.mark.parametrize("dtype,width,row_bytes", [
    ("fp4", 3, 2), ("int4", 1, 1), ("mxfp4", 32, 17), ("mxfp4", 33, 34),
    ("mxfp8", 1, 33), ("mxfp8", 65, 99), ("bf16", 3, 6),
])
def test_each_row_has_its_own_subbyte_and_mx_tail(dtype: str, width: int, row_bytes: int) -> None:
    tensor = FormulaTensorSpec("x", (3, 5, width), dtype)
    assert tensor.byte_size == 15 * row_bytes
    projection = evaluate_formula_kernel(FormulaKernelSpec("store", ("dst = x",), outputs=(tensor,)), _A5_HW)
    assert projection.write_bytes == 15 * row_bytes and not projection.read_bytes
    assert projection.hbm_us > 0 and projection.hbm_us == projection.resource_limit_us


def test_per_die_formula_serializes_shared_cube_and_overlaps_independent_resources() -> None:
    die = _ascend_hardware(_A5, "").dies[0]
    spec = FormulaKernelSpec(
        "projection", ("y = x @ w.T", "z = y + b"),
        inputs=(FormulaTensorSpec("x", (8, 64), "bf16"), FormulaTensorSpec("b", (128,), "fp32", False)),
        weights=(FormulaTensorSpec("w", (128, 64), "bf16"),),
        outputs=(FormulaTensorSpec("z", (8, 128), "bf16"),),
        matrix_flops=(("bf16", 2 * 8 * 64 * 64), ("bf16", 2 * 8 * 64 * 64)),
        vector_ops_fp32=8 * 128,
    )
    result = evaluate_formula_kernel(spec, die, active_aic=8, active_aiv=32)
    # A5 950DT has 32 AICs and 64 AIVs. The local bias never goes to HBM.
    assert result.read_bytes == 2 * (8 * 64 + 128 * 64)
    assert result.write_bytes == 2 * (8 * 128)
    cube = 2 * 8 * 128 * 64 * 1e6 / (dict(die.compute_peaks)["bf16"] * 8 / 32)
    vector = 8 * 128 * 1e6 / (dict(die.rates)["vector"] * 32 / 64)
    read = result.read_bytes * 1e6 / die.hbm_read_bytes_per_s.value
    write = result.write_bytes * 1e6 / die.hbm_write_bytes_per_s.value
    hbm = max(read, write) + die.hbm_rw_alpha * min(read, write)
    assert (result.cube_us, result.vector_us, result.hbm_us) == pytest.approx((cube, vector, hbm))
    assert result.resource_limit_us == pytest.approx(max(cube, vector, hbm))
    assert result.has_unbound_formula_ops and result.binding_state == "unbound_formula_projection"
    table = load_primitives(_A5)
    calibrated = evaluate_formula_kernel(spec, die, primitive_table=Slot.of(table))
    # The spreadsheet-style projection hashes resolved bands after parsing.
    # The signed source envelope is independently preserved by the Engine.
    assert calibrated.calibration_sha256 == table.canonical_envelope_sha256()
    assert not result.calibration_sha256
    assert replace(spec, inputs=(spec.inputs[0], replace(spec.inputs[1], hbm_resident=True))).resolved_abi_signature() != result.abi_signature_id
    with pytest.raises(ModelingError):
        evaluate_formula_kernel(spec, die, primitive_table=Slot.of(load_primitives("Ascend910_9362")))


def test_unbound_formula_rejects_invalid_inputs_and_empty_work() -> None:
    with pytest.raises(ModelingError, match="invalid_tensor"):
        FormulaTensorSpec("w", (1, False), "fp4")
    with pytest.raises(ModelingError, match="invalid_work"):
        FormulaKernelSpec("x", ("y = x",), vector_ops_fp32=float("nan"))
    with pytest.raises(ModelingError, match="work_required"):
        evaluate_formula_kernel(FormulaKernelSpec("x", ("y = x",)), _A5_HW)
    for active in (0, 33, True):
        with pytest.raises(ModelingError, match="invalid_core_count"):
            evaluate_formula_kernel(FormulaKernelSpec("x", ("y = x",), vector_ops_fp32=1), _A5_HW, active_aic=active)
