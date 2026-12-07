# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import re
from dataclasses import replace

import pytest
from mindie_agent.sim.ir.domain_types import KernelId, NodeId, PortName, RegionId
from mindie_agent.sim.ir.leaf_program import LeafStageSpec, ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import HyperConnKernelSpec
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.op_extended_contracts import (
    DslVariantDeclaration,
    FuseRegionDeclaration,
    PortByteCount,
    RegionCompilerDeclaration,
    RegionEdgeDeclaration,
    RewriteExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.rewrite.apply import TemplateBinding, resolve_scenario
from mindie_agent.sim.rewrite.catalog_replay import bind_catalog_recipe, replay_catalog_binding
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import RankOps, StepRequest
from mindie_agent.sim.templates.contracts import CatlassKernelSpec, FuseRegionSpec
from mindie_agent.sim.templates.dsl_catalog import ATTN_RES, ATTN_RES_HIDDEN_SIZE

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def scenario():
    case = compose_case("qwen3-8b", "Ascend950DT_9582", options={"tp": 1, "layers": 1})
    return resolve_scenario(case, StepRequest("decode", context=16, scope="model"))


def test_replay_rejects_declared_dsl_reference(scenario):
    shape = (1, ATTN_RES_HIDDEN_SIZE)
    op = OpSpec(
        "attn_res", "attention_residual", "decode", 0, 0, (), shape, shape, shape, shape,
        dtype="bf16",
        execution=OpExecutionContract(rewrite=Slot.of(RewriteExecutionDeclaration(
            dsl=Slot.of(DslVariantDeclaration(KernelId(ATTN_RES), problem=Slot.of(
                HyperConnKernelSpec(variant="attn_res_prefix", tokens=1, hidden_size=ATTN_RES_HIDDEN_SIZE),
            ))),
        ))),
    )
    binding = TemplateBinding("select", op.op_id, "K3", ATTN_RES, ())
    error = f"dsl_reference_lowering_retired:{op.op_id}:{ATTN_RES}"
    with pytest.raises(ModelingError, match=f"^{re.escape(error)}$"):
        replay_catalog_binding(scenario, RankOps(0, (op,)), op, binding, None, None)


def test_replay_lowers_catlass_binding(scenario):
    shape = (128, 128, 128)
    op = OpSpec(
        "gemm", "matmul", "decode", 0, 0, (), shape, shape, shape, shape,
        flops=2 * 128**3, dtype="bf16",
    )
    binding = TemplateBinding("select", op.op_id, "K2", "catlass.basic_pingpong", ())

    _, summary = replay_catalog_binding(scenario, RankOps(0, (op,)), op, binding, None, None)

    assert summary.tier == "K2"
    assert isinstance(summary.spec.value, CatlassKernelSpec)
    assert summary.spec.value.template_id == binding.template_id
    assert summary.issued_cube_flops_by_dtype == (("bf16", op.flops),)


def test_replay_binds_declared_fuse_region(scenario):
    shape = (1, 128)
    first = OpSpec(
        "first", "rmsnorm", "decode", 0, 0, (), shape, shape, shape, shape,
        vector_ops=128, dtype="bf16",
    )
    second = replace(first, op_id="second", deps=(first.op_id,))
    declaration = FuseRegionDeclaration(
        RegionId("norm_pair"), (NodeId(first.op_id), NodeId(second.op_id)),
        numerically_equivalent=Slot.of(True), backend=Slot.of("dsl_vec"),
        edge_routes=(RegionEdgeDeclaration(
            NodeId(first.op_id), 0, "norm_out", NodeId(second.op_id), ring_depth=Slot.of(1),
            iter_kind=Slot.of("tile_pipelined"), route_kind=Slot.of("ub->ub"),
            src_owner_axis=Slot.of("aiv"), dst_owner_axis=Slot.of("aiv"),
            representation=Slot.of("bf16"), layout=Slot.of("RowMajor"),
        ),),
        compiler_options=Slot.of(RegionCompilerDeclaration(
            edge_bytes=(PortByteCount(PortName("norm_out"), 256),),
            op_stages=tuple(LeafStageSpec(op.op_id, ResourceWorkTerms(aiv_ops=op.vector_ops))
                            for op in (first, second)),
        )),
    )
    fused = replace(first, op_id="rewrite:norm_pair", family="rewrite_fused")
    first = first.with_execution(OpExecutionContract(
        rewrite=Slot.of(RewriteExecutionDeclaration(fuse_regions=(declaration,))),
    ))
    datapath = scenario.datapath

    _, summary = bind_catalog_recipe(
        fused, (first, second), datapath, tier="K3", identifier="norm_pair", params=(),
        limits=(datapath.aic_count, datapath.aiv_count), die=0, replica=0,
    )

    assert summary.tier == "K3"
    assert isinstance(summary.spec.value, FuseRegionSpec)
    assert summary.op_ids == (first.op_id, second.op_id)
    assert dict(summary.vector_ops_by_pipe)["vector"] == first.vector_ops + second.vector_ops
