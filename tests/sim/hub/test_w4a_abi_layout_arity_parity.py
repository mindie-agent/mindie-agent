# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Zero-mock parity tests for declarative ABI launch port layout and arity contracts."""
from __future__ import annotations

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.ir.bindings import (
    DeclaredLaunchPortContract,
    DTypeCode,
    ModelingError,
    parse_declared_launch_port,
)
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.schema.step import StepRequest
from scripts.dev.audit_stage_e_launch_parity import plan_launches
from tests.sim.hub._fixtures import compose_hub_case as compose_case
from tests.sim.hub._fixtures import evaluate_hub_step as evaluate_step


def test_w4a_declarative_launch_ports_and_real_dsv32_parity() -> None:
    for bad in ("bad", "x:int8:INVALID", "x:int8:ND:no_at", "x:notadtype:ND:@0"):
        with pytest.raises(ModelingError):
            parse_declared_launch_port(bad)
    contract = DeclaredLaunchPortContract(tuple(parse_declared_launch_port(t) for t in ("x1::ND:@0", "x2::FRACTAL_NZ:@weight", "scale:fp32:ND:@cols")), (parse_declared_launch_port("y::ND:@0"),))
    ins = (TensorPortContract("x", "ND", DTypeCode.INT8, (8, 64), (8, 64), 512, 512), TensorPortContract("weight", "ND", DTypeCode.INT8, (128, 64), (128, 64), 8192, 8192))
    outs = (TensorPortContract("y", "ND", DTypeCode.BF16, (8, 128), (8, 128), 2048, 2048),)
    in_p, out_p = contract.project(ins, outs)
    assert (tuple(p.storage_format for p in in_p), in_p[0].physical_shape, in_p[0].dtype, out_p[0].physical_shape, tuple(p.storage_format for p in contract.with_weight_nz(False).project(ins, outs)[0])) == (("ND", "FRACTAL_NZ", "ND"), (8, 64), DTypeCode.INT8, (8, 128), ("ND", "ND", "ND"))
    with pytest.raises(ModelingError):
        DeclaredLaunchPortContract((parse_declared_launch_port("x::ND:@5"),), contract.outputs).project(ins, outs)
    reg = default_abi_registry()
    assert any(ot == ("y:int32:ND",) for ot in next(e for e in reg.get_snapshot("A3").entries if e.entry_id == "a3_cann_grouped_matmul").allowed_output_tuples)
    assert all((a := next(e for e in reg.get_snapshot(arch).entries if e.entry_id.endswith("_cann_adds"))).device_kernel_expansion == ("Add",) and set(a.tuple_core_types) == {"AIV"} and a.launch_ports.present and len(a.launch_ports.value.inputs) == 1 for arch in ("A2", "A3", "A5"))
    ev = evaluate_step(compose_case("deepseek-v3.2", "Ascend910_9362", options={"parallel": {"tp": 8, "dp": 1, "ep": 8}, "quant": "w8a8_dynamic", "layers": 4}), StepRequest(phase="decode", tokens=8, context=1024, sequences=8, admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE))
    by_sym = {row.symbol: row for row in plan_launches(ev.physical_plan, ev.evaluated_origin, 0)}
    assert by_sym["RmsNorm"].output_dtypes == ("bf16", "fp32") and by_sym["Slice"].input_layouts == ("ND", "ND", "ND") and by_sym["GroupedMatmulSwigluQuant"].input_layouts == ("ND", "FRACTAL_NZ", "ND", "ND", "ND") and by_sym["GroupedMatmul"].input_layouts == ("ND", "FRACTAL_NZ", "ND", "ND", "ND") and len(by_sym["MlaPreprocess"].input_layouts or ()) == 23 and (by_sym["MlaPreprocess"].input_layouts or ())[3] == "FRACTAL_NZ"
