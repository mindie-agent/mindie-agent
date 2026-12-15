# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for leaf_replay and matrix_replay SSA execution builders."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.op_domain_contracts import TensorLayoutDeclaration
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.execution import leaf_replay, matrix_replay
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.program.binding import RecipeContext
from mindie_agent.sim.prediction.program.recipes import ExecutionPrograms
from mindie_agent.sim.prediction.program.stages import KernelProgram, ParallelProgram
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.primitives.loader import bind_primitive_table
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.workload import RequestView
from tests.sim.prediction._helpers import compose_pred_case

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"


def test_leaf_replay_logical_core_typed_dispatch() -> None:
    """leaf_replay *_logical uses strongly-typed semantic_kind / ffn_role with 0 .recipe dispatch."""
    case = compose_pred_case("deepseek-v3.2", _A3, options={"admission_mode": _PROBE, "layers": 1, "tp": 1})
    programs = leaf_replay.LeafReplayPrograms(ExecutionPrograms(), case)
    views = (RequestView.create("req0", 1, 64, False, "decode", draft_verify=False, draft_prepare=False),)
    geometry = Geometry(case.machine.dies[0].aic_count, requests=views, rank=0)

    # 1. Sampling node -> declared_sampling via semantic_kind == "sampling"
    sb = LogicalGraphBuilder(layer_idx=-1, role="decode", stage=0, requests=("req0",))
    sb.native_vector(
        ((PortName("x"), sb.input("x", (1, 1024), DTypeCode.BF16)),),
        family=OpFamilyId("sampling"), output_dtype=Slot.of(DTypeCode.BF16), name="draft0.sample_0",
    )
    (samp_node,) = sb.emit_logical_nodes()
    iso_samp = leaf_replay.isolate_for_replay_logical(samp_node)
    assert iso_samp.data_deps == () and iso_samp.control_deps == ()
    phys_samp = programs.physical_logical(samp_node, geometry)
    assert phys_samp.abi_binding.implementation_id == "declared_sampling"
    spec_contract = leaf_replay.speculative_contract_logical(samp_node, views, runtime=case.runtime)
    assert spec_contract.num_speculative_tokens == 0
    assert leaf_replay.declared_kernel_logical(samp_node) is None

    # 2. route_normalize node -> route_normalize via execution.moe.ffn_role == Slot.of("route_normalize")
    rb = LogicalGraphBuilder(layer_idx=0, role="decode", stage=0, requests=("req0",))
    rb.native_vector(
        ((PortName("x"), rb.input("x", (4, 8), DTypeCode.FP32)),),
        family=OpFamilyId("vector"), output_dtype=Slot.of(DTypeCode.FP32), name="l0.route_norm",
    )
    (rn_node,) = rb.emit_logical_nodes()
    rn_node = replace(
        rn_node,
        execution=replace(
            rn_node.execution,
            moe=replace(rn_node.execution.moe, ffn_role=Slot.of("route_normalize")),
        ),
    )
    phys_rn = programs.physical_logical(rn_node, geometry)
    assert phys_rn.abi_binding.implementation_id == "route_normalize"
    assert phys_rn.occurrence_key == (0, 0, 0, "l0.route_norm")
    assert phys_rn.source_logical_ids == ("l0.route_norm",)


def test_matrix_replay_logical_core_dense_grouped_and_k_axis() -> None:
    """matrix_replay *_logical lowers dense, grouped, and k_axis SSA GEMM nodes natively."""
    case = compose_pred_case("deepseek-v3.2", _A3, options={"admission_mode": _PROBE, "layers": 1, "tp": 1})
    die = case.machine.dies[0]
    dp = datapath_for_die(die)
    die_rates = dict(die.rates)
    res_names = {k: k for k in die_rates}
    rates = {k: float(v) / 1000.0 for k, v in die_rates.items()}

    # 1. Dense GEMM with padded_m via output_layout.storage_shape and NZ weight layout
    builder = LogicalGraphBuilder(layer_idx=0, role="decode", stage=0, requests=("req0",))
    a = builder.input("a", (8, 512), DTypeCode.BF16)
    builder.matmul(a, weight_shape=(256, 512), name="l0.dense_gemm")
    (dense_node,) = builder.emit_logical_nodes()
    dense_node = replace(
        dense_node,
        ports=replace(
            dense_node.ports,
            output_layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of((8, 256)), storage_shape=Slot.of((16, 256)),
            )),
        ),
        quant=replace(dense_node.quant, weight_layout=Slot.of("NZ")),
    )
    dense_spec = matrix_replay.matrix_kernel_spec_logical(
        dense_node, dense_node.execution.matrix.value_or(MatrixExecutionDeclaration()),
    )
    assert isinstance(dense_spec, MatrixKernelSpec)
    assert (dense_spec.m, dense_spec.n, dense_spec.k, dense_spec.padded_m) == (8, 256, 512, 16)
    assert dense_spec.layout_b == "NZ"
    wport = matrix_replay.weight_port_logical(dense_node, dense_spec, 1)
    assert wport.port_name == "weight" and wport.logical_shape == (256, 512)

    ctx = RecipeContext(
        dense_node, {}, res_names, rates, die.aic_count,
        compute_peaks=dict(die.compute_peaks), datapath=dp,
        primitive_table=bind_primitive_table(dp.sku, mode="bundled", datapath=Slot.of(dp)),
    )
    recipe = matrix_replay.MatrixReplayRecipe()
    prog_logical = recipe.lower_logical(dense_node, ctx)
    assert isinstance(prog_logical, KernelProgram)
    assert [s.name for s in prog_logical.stages] == ["setup", "matrix"]
    assert prog_logical.stages[1].program.present

    # 2. Grouped MoE GEMM
    grouped_node = replace(
        dense_node,
        op_id="l0.grouped_gemm",
        semantic_kind="grouped_gemm",
        execution=replace(
            dense_node.execution,
            matrix=Slot.of(MatrixExecutionDeclaration()),
            lowering=replace(dense_node.execution.lowering, matrix_groups=Slot.of(4)),
        ),
    )
    grouped_spec = matrix_replay.matrix_kernel_spec_logical(
        grouped_node, grouped_node.execution.matrix.value,
    )
    assert grouped_spec.grouped.present and len(grouped_spec.grouped.value.group_rows) == 4
    prog_grouped = recipe.lower_logical(grouped_node, ctx)
    assert isinstance(prog_grouped, KernelProgram)

    # 3. K-axis split GEMM -> ParallelProgram over k-partitions
    k_axis_node = replace(
        dense_node,
        op_id="l0.k_axis_gemm",
        execution=replace(
            dense_node.execution,
            matrix=Slot.of(MatrixExecutionDeclaration(
                native_matrix_mode=Slot.of("k_axis"),
                group_list_values=Slot.of((256, 256)),
            )),
        ),
    )
    k_prog = recipe.lower_logical(k_axis_node, ctx)
    assert isinstance(k_prog, KernelProgram)
    assert [s.name for s in k_prog.stages] == ["setup", "groups"]
    assert isinstance(k_prog.stages[1].program.value, ParallelProgram)
    assert len(k_prog.stages[1].program.value.programs) == 2
