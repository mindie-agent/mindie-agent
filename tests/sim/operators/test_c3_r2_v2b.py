# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock white-box tests for V2b GDN packed storage views, ref state, and SP MemSet/PadV3 alignment."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.backends.abi_registry import default_abi_registry, resolve_entry_launch_ports
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    DeclaredLaunchPort,
    DeclaredLaunchPortContract,
    DTypeCode,
    ModelingError,
    NodeId,
    PortName,
    ResolvedAbiCapability,
)
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StorageFormat,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import RecurrentKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend import gdn_call_builders as gcb
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Resource
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    _CausalDualLaunchProgram,
    lower_leaf_program,
)
from mindie_agent.sim.prediction.sharding import sequence_parallel
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from scripts.dev.audit_stage_e_launch_parity import plan_launches

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_RC1 = StackReleasePin.ASCEND_V0340RC1.value
_NIGHTLY = StackReleasePin.ASCEND_NIGHTLY.value
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


def _port(
    name: str,
    shape: tuple[int, ...],
    dtype: DTypeCode = DTypeCode.BF16,
    *,
    fmt: StorageFormat = "ND",
    producer: str = "",
    producer_port: str = "",
) -> TensorPortContract:
    nbytes = int(round(math.prod(shape) * dtype_bytes(dtype.value))) if shape else 0
    return TensorPortContract(
        port_name=name,
        storage_format=fmt,
        dtype=dtype,
        logical_shape=shape,
        physical_shape=shape,
        payload_bytes=nbytes,
        physical_bytes=nbytes,
        producer_op_id=producer,
        producer_port_name=producer_port,
    )


def _sig(role: str, shape: tuple[int, ...], dtype: str = "bf16") -> OperandPortSig:
    return OperandPortSig.create(
        role=role,
        dtype=dtype,
        layout="ND",
        shape=shape,
        transposed=False,
        quant_mode="dense",
        group_shape=(),
        scale_dtype="none",
        scale_shape=(),
    )


@dataclass(frozen=True, slots=True)
class _ExplicitViewPort:
    port_name: str
    physical_shape: tuple[int, ...]
    dtype: DTypeCode
    storage_format: str
    storage_numel: int
    storage_offset: int


def _ts(name: str, shape: tuple[int, ...], dt: DTypeCode = DTypeCode.BF16) -> TensorSpec:
    return TensorSpec(name, shape, dt, int(round(math.prod(shape) * dtype_bytes(dt.value))))


def _sp_plan(
    *,
    tokens_global: int,
    input_rows: int,
    tp: int = 4,
    padding: str = "right_to_tp",
    sp_pad_provider: str = "constant_pad_nd",
) -> sequence_parallel.SequenceParallelPlan:
    return sequence_parallel.SequenceParallelPlan(
        implementation=sequence_parallel.IMPLEMENTATION,
        tokens_global=tokens_global,
        tokens_local=tokens_global // tp,
        cohort_tokens=tokens_global,
        source_partitions=1,
        tp=tp,
        ep=tp,
        dp=1,
        phases=("decode",),
        source=(),
        assumptions=(),
        padding=padding,
        input_rows=input_rows,
        valid_global=input_rows,
        sp_scope="stage_entry_all_layers",
        sp_pad_provider=sp_pad_provider,
    )


# ---------------------------------------------------------------------------
# 1. GDN Packed Storage View Launch Projection vs Contiguous Buffer Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stack", "rows", "expected_qkv", "expected_beta_g"),
    [
        (_NIGHTLY, 1, ("2048", "1536", "1024"), ("16", "8")),
        (_NIGHTLY, 4, ("8192", "7680", "7168"), ("4,8", "4,8")),
        (_NIGHTLY, 16, ("32768", "32256", "31744"), ("16,8", "16,8")),
        (_RC1, 4, ("8192", "7680", "7168"), ("64", "56")),
    ],
)
def test_gdn_v2_packed_storage_views_project_full_storage_minus_offset_while_preserving_3d_physics(
    stack: str,
    rows: int,
    expected_qkv: tuple[str, str, str],
    expected_beta_g: tuple[str, str],
) -> None:
    case = compose_case("qwen3.6-35b-a3b", _A3, options={
        "layers": 1, "tp": 4, "dp": 1, "ep": 4, "quant": "bf16",
        "stack_version": stack, "admission_mode": _PROBE,
    })
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, 256, rows, scope="body", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    receipt = spine.evaluate(plan, "body")
    assert receipt.subgraph_conservation.value.is_clean

    # Logical 3D shapes, strides, and storage_elements stay intact on the logical NativeCallDeclaration.
    logical_scan = next(
        n for n in inv.program.graph.nodes_by_rank[0][1] if n.op_id == "s0.l0.decode_recurrent_scan"
    )
    nat = logical_scan.execution.lowering.native_implementation.value
    nat_in = {p.port.value: p for p in nat.inputs}
    assert nat_in["query"].shape == Slot.of((rows, 4, 128))
    assert nat_in["key"].shape == Slot.of((rows, 4, 128))
    assert nat_in["value"].shape == Slot.of((rows, 8, 128))
    assert nat_in["query"].layout.value.storage_elements == Slot.of(rows * 2048)
    assert nat_in["key"].layout.value.offset == 512
    assert nat_in["value"].layout.value.offset == 1024
    if rows > 1:
        assert nat_in["query"].layout.value.strides == (2048, 128, 1)
        assert nat_in["key"].layout.value.strides == (2048, 128, 1)
        assert nat_in["value"].layout.value.strides == (2048, 128, 1)

    # PhysicalKernelOp keeps logical 3D shapes intact for physics & work computation.
    (op,) = (k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l0.decode_recurrent_scan")
    assert isinstance(op.spec, RecurrentKernelSpec)
    assert op.abi_binding.aclnn_symbol == cann_symbols.RecurrentGatedDeltaRuleV2
    in_ports = {p.port_name: p for p in op.input_ports}
    assert in_ports["query"].logical_shape == (rows, 4, 128)
    assert in_ports["key"].logical_shape == (rows, 4, 128)
    assert in_ports["value"].logical_shape == (rows, 8, 128)
    assert in_ports["beta"].logical_shape == (rows, 8)
    assert in_ports["g"].logical_shape == (rows, 8)

    registry = DefaultLeafFamilyRegistry()
    leaf_op = leaf_occurrence(op, registry)
    program = registry.lookup(leaf_op).kernel.build_program(leaf_op, plan.hardware_env)
    assert program.total_work.total_aiv_ops == op.spec.gdn_decode_work()
    assert program.memory_delta.persistent_delta_bytes == 0

    # Launch projection subtracts storage_offset from FULL storage_numel (not view numel!).
    launches = [
        launch for launch in plan_launches(plan, receipt, 0)
        if launch.symbol == "RecurrentGatedDeltaRule"
    ]
    assert len(launches) == 1
    launch = launches[0]
    assert launch.input_shapes is not None
    assert launch.input_shapes[:3] == expected_qkv
    assert (launch.input_shapes[3], launch.input_shapes[7]) == expected_beta_g
    assert launch.input_shapes[4] == f"{rows},8,128,128"
    assert launch.input_shapes[5:7] == (f"{rows + 1}", f"{rows}")
    assert launch.input_shapes[8:10] == ("8", "8")
    assert launch.output_shapes == (f"{rows},8,128", f"{rows},8,128,128")
    assert launch.output_dtypes == ("bf16", "fp32")


def test_gdn_v2_a5_tp1_packed_qkv_and_contiguous_prepare_gates() -> None:
    case = compose_case("qwen3.6-35b-a3b", _A5, options={
        "admission_mode": _PROBE, "quant": "w8a8_mxfp8", "layers": 1, "tp": 1, "dp": 2, "ep": 2,
        "stack_version": _NIGHTLY, "graph_capture_mode": "full",
        "concurrency": 8, "prompt_tokens": 512, "output_tokens": 8, "enable_fused_mc2": 0,
        "installed_providers": ["cann_ops_transformer"], "moe_comm_mode": "dynamic",
    })
    _, _, _, plan = compile_origin_step(case, StepRequest("decode", 1, 512, (4, 4), scope="body", admission_mode=_PROBE))
    (op,) = (k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l0.decode_recurrent_scan")
    in_p, out_p = op.abi_binding.project_launch_ports(op.input_ports, op.output_ports)
    # 4 * (16*128 + 16*128 + 32*128) = 4 * 8192 = 32768; offsets 0, 2048, 4096.
    assert tuple(p.physical_shape for p in in_p[:3]) == ((32768,), (30720,), (28672,))
    # fused_gdn_prepare outputs separate contiguous beta & alpha buffers -> stay 2D (4, 32).
    assert in_p[3].physical_shape == (4, 32)
    assert in_p[7].physical_shape == (4, 32)
    assert tuple((p.physical_shape, p.dtype) for p in out_p) == (
        ((4, 32, 128), DTypeCode.BF16),
        ((4, 32, 128, 128), DTypeCode.FP32),
    )


def test_gdn_packed_projection_guards_independent_buffers_explicit_views_and_other_backends() -> None:
    reg = default_abi_registry()
    v2_entry = next(e for e in reg.lookup(cann_symbols.RecurrentGatedDeltaRuleV2, "A3"))
    operands = (
        _sig("query", (4, 4, 128), "bf16"),
        _sig("key", (4, 4, 128), "bf16"),
        _sig("value", (4, 8, 128), "bf16"),
        _sig("beta", (4, 8), "bf16"),
        _sig("state", (8, 8, 128, 128), "fp32"),
        _sig("actual_seq_lengths", (5,), "int32"),
        _sig("ssm_state_indices", (4,), "int32"),
        _sig("g", (4, 8), "bf16"),
        _sig("A_log", (8,), "fp32"),
        _sig("dt_bias", (8,), "fp32"),
    )
    lp_slot = resolve_entry_launch_ports(v2_entry, operands, (_sig("out", (4, 8, 128), "bf16"),))
    assert lp_slot.present
    lp = lp_slot.value

    # (a) Contiguous independent buffers (empty producer_op_id or distinct producers) NEVER flatten!
    indep_inputs = (
        _port("query", (4, 4, 128), producer="q_buf", producer_port="output"),
        _port("key", (4, 4, 128), producer="k_buf", producer_port="output"),
        _port("value", (4, 8, 128), producer="v_buf", producer_port="output"),
        _port("beta", (4, 8), producer="prepare", producer_port="beta"),
        _port("state", (8, 8, 128, 128), DTypeCode.FP32),
        _port("actual_seq_lengths", (5,), DTypeCode.INT32),
        _port("ssm_state_indices", (4,), DTypeCode.INT32),
        _port("g", (4, 8), producer="prepare", producer_port="alpha"),
        _port("A_log", (8,), DTypeCode.FP32),
        _port("dt_bias", (8,), DTypeCode.FP32),
    )
    indep_in, indep_out = lp.project(indep_inputs, (_port("out", (4, 8, 128)),))
    assert tuple(p.physical_shape for p in indep_in[:4]) == ((4, 4, 128), (4, 4, 128), (4, 8, 128), (4, 8))
    assert indep_in[7].physical_shape == (4, 8)
    assert tuple((p.physical_shape, p.dtype) for p in indep_out) == (
        ((4, 8, 128), DTypeCode.BF16),
        ((8, 8, 128, 128), DTypeCode.FP32),
    )

    # (b) Explicit storage_numel/storage_offset subtracts from FULL storage_numel (not view numel).
    explicit_inputs = (
        _ExplicitViewPort("query", (4, 4, 128), DTypeCode.BF16, "ND", storage_numel=12288, storage_offset=0),
        _ExplicitViewPort("key", (4, 4, 128), DTypeCode.BF16, "ND", storage_numel=12288, storage_offset=512),
        _ExplicitViewPort("value", (4, 8, 128), DTypeCode.BF16, "ND", storage_numel=12288, storage_offset=1024),
        _ExplicitViewPort("beta", (4, 8), DTypeCode.BF16, "ND", storage_numel=32, storage_offset=0),
        _port("state", (8, 8, 128, 128), DTypeCode.FP32),
        _port("actual_seq_lengths", (5,), DTypeCode.INT32),
        _port("ssm_state_indices", (4,), DTypeCode.INT32),
        _ExplicitViewPort("g", (4, 8), DTypeCode.BF16, "ND", storage_numel=32, storage_offset=0),
        _port("A_log", (8,), DTypeCode.FP32),
        _port("dt_bias", (8,), DTypeCode.FP32),
    )
    exp_in, _ = lp.project(explicit_inputs, (_port("out", (4, 8, 128)),))
    assert tuple(p.physical_shape for p in exp_in[:3]) == ((12288,), (11776,), (11264,))
    assert exp_in[3].physical_shape == (4, 8)
    assert exp_in[7].physical_shape == (4, 8)

    # (c) Non-ND (FRACTAL_NZ) layout is never flattened even when sharing a producer.
    nz_inputs = (
        _port("query", (4, 4, 128), fmt="FRACTAL_NZ", producer="shared", producer_port="output"),
        _port("key", (4, 4, 128), fmt="FRACTAL_NZ", producer="shared", producer_port="output"),
        _port("value", (4, 8, 128), fmt="FRACTAL_NZ", producer="shared", producer_port="output"),
        *indep_inputs[3:],
    )
    nz_in, _ = lp.project(nz_inputs, (_port("out", (4, 8, 128)),))
    assert tuple(p.physical_shape for p in nz_in[:3]) == ((4, 4, 128), (4, 4, 128), (4, 8, 128))

    # (d) recover=True returns EMPTY_SLOT (uses gdn_verify_outputs, not RecurrentGatedDeltaRuleV2).
    q_val = TensorValue("conv", DTypeCode.BF16, TensorLayout.contiguous((1, 4, 4, 128)))
    k_val = TensorValue("conv", DTypeCode.BF16, TensorLayout.contiguous((1, 4, 4, 128)))
    v_val = TensorValue("conv", DTypeCode.BF16, TensorLayout.contiguous((1, 4, 8, 128)))
    b_val = TensorValue("gates", DTypeCode.BF16, TensorLayout.contiguous((1, 4, 8)))
    case = compose_case("qwen3.6-35b-a3b", _A3, options={
        "layers": 1, "tp": 4, "ep": 4, "quant": "bf16", "stack_version": _NIGHTLY, "admission_mode": _PROBE,
    })
    assert gcb.fla_recurrent_call(
        case.runtime, values=(q_val, k_val, v_val), beta=b_val, decay=b_val,
        tokens=4, lengths=(2, 2), slots=(0, 1), heads=8, state_dtype="fp32",
        recover=True, spec_decode=True, fused_parameters=(),
    ) == EMPTY_SLOT

    # (e) Standalone prefill scan and legacy V1 RecurrentGatedDeltaRule retain existing contracts.
    prefill_call = gcb.make_call_logical("scan_prefill", {
        "lengths": [128], "k_heads": 4, "v_heads": 8, "k_dim": 128, "v_dim": 128, "chunk": 64,
    })
    assert prefill_call.nodes[0].execution.kernels.value.recurrent.value.variant == "gdn_prefill_chunk64"
    v1_entry = next(e for e in reg.lookup(cann_symbols.RecurrentGatedDeltaRule, "A5"))
    v1_lp = resolve_entry_launch_ports(v1_entry)
    assert v1_lp.present and v1_lp == v1_entry.launch_ports


# ---------------------------------------------------------------------------
# 2. b29281f4 GDN Mutable State Output Arity=2 Verification (With/Without Optionals)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state_dtype", [DTypeCode.FP32, DTypeCode.BF16])
@pytest.mark.parametrize("with_g", [False, True])
@pytest.mark.parametrize("with_accepted", [False, True])
@pytest.mark.parametrize("with_fused_params", [False, True])
def test_gdn_v2_mutable_state_output_arity_2_across_optional_inputs(
    state_dtype: DTypeCode,
    with_g: bool,
    with_accepted: bool,
    with_fused_params: bool,
) -> None:
    state_layout = TensorLayoutDeclaration(
        shape=Slot.of((6, 8, 128, 128)),
        strides=(131072, 16384, 128, 1),
        storage_shape=Slot.of((6, 8, 128, 128)),
        offset=0,
    )
    state_geo = TensorGeometry(
        PortName("state"),
        dtype=Slot.of(state_dtype),
        shape=Slot.of((6, 8, 128, 128)),
        layout=Slot.of(state_layout),
        producer=Slot.of(NodeId("s0.l0.ssm_cache")),
        producer_port=Slot.of(PortName("ssm_state")),
        data_version=Slot.of(3),
    )
    out_geo = TensorGeometry(PortName("out"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((4, 8, 128)))
    call_inputs: list[TensorGeometry] = [
        TensorGeometry(PortName("query"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((4, 4, 128))),
        TensorGeometry(PortName("key"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((4, 4, 128))),
        TensorGeometry(PortName("value"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((4, 8, 128))),
        TensorGeometry(PortName("beta"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((4, 8))),
        state_geo,
        TensorGeometry(PortName("actual_seq_lengths"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((3,))),
        TensorGeometry(PortName("ssm_state_indices"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((4,))),
    ]
    g_dtype = DTypeCode.BF16 if with_fused_params else DTypeCode.FP32
    if with_g:
        call_inputs.append(TensorGeometry(PortName("g"), dtype=Slot.of(g_dtype), shape=Slot.of((4, 8))))
    if with_accepted:
        call_inputs.append(TensorGeometry(PortName("num_accepted_tokens"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((2,))))
    if with_fused_params:
        call_inputs.append(TensorGeometry(PortName("A_log"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of((8,))))
        call_inputs.append(TensorGeometry(PortName("dt_bias"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of((8,))))
    call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.RecurrentGatedDeltaRuleV2),
        inputs=tuple(call_inputs),
        outputs=(out_geo,),
    )
    port_contract = gcb.gdn_fla_outputs(call)
    assert port_contract.primary_output == Slot.of(PortName("out"))
    assert len(port_contract.tensor_outputs) == 2
    assert port_contract.tensor_outputs[0] is out_geo
    # Exact memory identity, layout, dtype, alias, and data_version preserved without duplication.
    assert port_contract.tensor_outputs[1] is state_geo
    assert port_contract.tensor_outputs[1].layout == Slot.of(state_layout)
    assert port_contract.tensor_outputs[1].dtype == Slot.of(state_dtype)
    assert port_contract.tensor_outputs[1].producer == Slot.of(NodeId("s0.l0.ssm_cache"))
    assert port_contract.tensor_outputs[1].producer_port == Slot.of(PortName("ssm_state"))
    assert port_contract.tensor_outputs[1].storage_bytes == EMPTY_SLOT

    # Launch projection yields strictly 2 outputs (out, state) with both 1-output and 2-output physical lists.
    reg = default_abi_registry()
    v2_entry = next(e for e in reg.lookup(cann_symbols.RecurrentGatedDeltaRuleV2, "A3"))
    sigs = tuple(_sig(g.port.value, g.shape.value, g.dtype.value.value) for g in call_inputs)
    lp = resolve_entry_launch_ports(v2_entry, sigs, (_sig("out", (4, 8, 128), "bf16"),)).value
    phys_in = tuple(_port(g.port.value, g.shape.value, g.dtype.value) for g in call_inputs)
    out_only = (_port("out", (4, 8, 128), DTypeCode.BF16),)
    out_with_state = (out_only[0], _port("state", (6, 8, 128, 128), state_dtype))
    for phys_out in (out_only, out_with_state):
        proj_in, proj_out = lp.project(phys_in, phys_out)
        assert len(proj_in) == len(call_inputs)
        assert len(proj_out) == 2
        assert proj_out[0].physical_shape == (4, 8, 128) and proj_out[0].dtype == DTypeCode.BF16
        assert proj_out[1].physical_shape == (6, 8, 128, 128) and proj_out[1].dtype == state_dtype
        assert proj_out[1].storage_format == "ND"


def test_gdn_fla_outputs_and_ref_port_fail_closed_when_state_missing() -> None:
    missing_state_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.RecurrentGatedDeltaRuleV2),
        inputs=(TensorGeometry(PortName("query"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((1, 4, 128))),),
        outputs=(TensorGeometry(PortName("out"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((1, 8, 128))),),
    )
    with pytest.raises(ModelingError, match="gdn_fla_outputs_missing_state_input"):
        gcb.gdn_fla_outputs(missing_state_call)

    contract = DeclaredLaunchPortContract(
        (DeclaredLaunchPort("query", "", "ND", "@0"),),
        (DeclaredLaunchPort("out", "", "ND", "@0"), DeclaredLaunchPort("state", "", "ND", "@ref:state")),
    )
    with pytest.raises(ModelingError, match="abi_launch_port_ref_missing:state:state"):
        contract.project((_port("query", (1, 4, 128)),), (_port("out", (1, 8, 128)),))


def test_gdn_v2_no_duplicate_state_hbm_read_write_or_allocation() -> None:
    rows, hv, dk = 4, 8, 128
    case = compose_case("qwen3.6-35b-a3b", _A3, options={
        "layers": 1, "tp": 4, "dp": 1, "ep": 4, "quant": "bf16",
        "stack_version": _NIGHTLY, "admission_mode": _PROBE,
    })
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, 256, rows, scope="body", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(inv.program, inv)
    (op,) = (k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l0.decode_recurrent_scan")
    assert [(p.port_name, p.physical_shape, p.dtype) for p in op.output_ports] == [
        ("out", (rows, hv, dk), DTypeCode.BF16),
        ("state", (rows, hv, dk, dk), DTypeCode.FP32),
    ]
    leaf = spine.lower_kernel(op, plan.hardware_env).source
    state_bytes = rows * hv * dk * dk * 4
    out_bytes = rows * hv * dk * 2
    assert leaf.memory_delta.persistent_delta_bytes == 0
    # State is read once and written once alongside out (no duplicate state R/W from 2-output Ref port).
    assert leaf.total_work.hbm_write_bytes == state_bytes + out_bytes
    assert state_bytes < leaf.total_work.hbm_read_bytes < 2 * state_bytes


# ---------------------------------------------------------------------------
# 3. SP MemSet -> PadV3 Dual Launch Alignment & Real BOOL/INT32 Fill Preservation
# ---------------------------------------------------------------------------


def test_sp_a3_dual_pad_owns_memset_padv3_without_spurious_fill_and_preserves_causal_timing() -> None:
    case_a3 = compose_case("minimax-m3.1-flash", _A3, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "bf16",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1, "admission_mode": _PROBE,
    })
    spine_a3 = CanonicalOriginSpine(case_a3)
    inv_pad = spine_a3.resolve_invocation(StepRequest("decode", 1, 256, 1, scope="model", admission_mode=_PROBE))
    plan_pad = spine_a3.compile_physical_plan(inv_pad.program, inv_pad)
    plan_pad.validate_executable_abis()
    assert plan_pad.verify_work_conservation().value.is_clean
    receipt_pad = spine_a3.evaluate(plan_pad, "model")
    assert receipt_pad.subgraph_conservation.value.is_clean

    r0_ops = {k.occurrence_key[-1]: k for k in plan_pad.kernels_by_rank[0][1]}
    r0_rec = {kr.occurrence_key[-1]: kr for kr in receipt_pad.kernels if kr.occurrence_key[2] == 0}
    # No spurious .memset InplaceFillScalar op emitted alongside ConstantPadNd.
    assert not any(oid.endswith(".memset") for oid in r0_ops)

    launches = plan_launches(plan_pad, receipt_pad, 0)
    # ZERO spurious Fill[Mpad, D] launches!
    assert not any(launch.symbol == "Fill" for launch in launches)
    pad_launches = [launch for launch in launches if launch.abi == cann_symbols.ConstantPadNd]
    # 6 padded boundaries (sp_shard + 4x tp_attn.reduce_scatter.pad + shared.sp_scatter.pad) -> 6 pairs of (MemSet, PadV3).
    assert len(pad_launches) == 12
    for idx in range(0, len(pad_launches), 2):
        memset_l, padv3_l = pad_launches[idx], pad_launches[idx + 1]
        assert (memset_l.symbol, padv3_l.symbol) == ("MemSet", "PadV3")
        assert memset_l.parent == padv3_l.parent
        # Memory MemSet N/A ports are NOT projected as Fill[Mpad, D].
        assert memset_l.input_shapes is None and memset_l.output_shapes is None
        assert padv3_l.input_shapes is None and padv3_l.output_shapes is None

    single_floor_ms = next(
        ms for role, ms in reversed(plan_pad.hardware_env.microarch.value.invocation_floors_ms) if role == "vector"
    )
    expected_full_bytes = 4 * 6144 * 2
    expected_payload_bytes = 1 * 6144 * 2
    for oid in ("sp_shard", "s0.l0.tp_attn.reduce_scatter.pad", "s0.l3.shared.sp_scatter.pad"):
        op = r0_ops[oid]
        assert op.abi_binding.aclnn_symbol == cann_symbols.ConstantPadNd
        assert op.abi_binding.device_kernel_expansion == ("MemSet", "PadV3")
        lowered = spine_a3.lower_kernel(op, plan_pad.hardware_env)
        assert isinstance(lowered.program, _CausalDualLaunchProgram)
        src = lowered.source
        assert src.total_work.hbm_read_bytes == expected_payload_bytes
        assert src.total_work.hbm_write_bytes == expected_full_bytes + expected_payload_bytes
        assert r0_rec[oid].duration_us > 2.0 * single_floor_ms * 1000.0


def test_real_bool_and_int32_fill_preserve_exact_launch_shapes() -> None:
    reg = default_abi_registry()
    fill_entry = next(e for e in reg.lookup(cann_symbols.InplaceFillScalar, "A3"))
    assert fill_entry.device_kernel_expansion == ("Fill",)
    fill_abi = ResolvedAbiCapability(
        implementation_id="fill_scalar",
        aclnn_symbol=cann_symbols.InplaceFillScalar,
        abi_available=True,
        fallback_reason=EMPTY_SLOT,
        launch_path="aclnn",
        binding_origin="caller",
        comm_quant_mode=EMPTY_SLOT,
        abi_id=cann_symbols.InplaceFillScalar,
        abi_verification_basis="verified_shipping",
        device_kernel_expansion=fill_entry.device_kernel_expansion,
        declared_launch_ports=resolve_entry_launch_ports(fill_entry),
    )
    for dt, shape in (
        (DTypeCode.BOOL, (1,)),
        (DTypeCode.BOOL, (4,)),
        (DTypeCode.INT32, (1,)),
        (DTypeCode.INT32, (1, 2048)),
    ):
        in_p, out_p = fill_abi.project_launch_ports(
            (_port("self", shape, dt),),
            (_port("output", shape, dt),),
        )
        assert len(out_p) == 1
        assert out_p[0].physical_shape == shape
        assert out_p[0].dtype == dt
        assert out_p[0].storage_format == "ND"
        assert in_p[0].dtype in {DTypeCode.INT64, dt}


def test_sp_cat_zeros_constant_pad_mutual_exclusivity_a5_and_aligned_invariance() -> None:
    prod_node = LogicalOpNode(
        "s0.l0.o_proj", "o_projection", 0, "decode",
        (_ts("x", (5, 512)),), (_ts("output", (5, 512)),),
        ("s0.l0.attn",), (), "o_projection",
        input_producers=((0, "s0.l0.attn", "output"),), stage=0, requests=("r0",),
    )
    ar_node = LogicalOpNode(
        "s0.l0.tp_attn", "allreduce", 0, "decode",
        (_ts("output", (5, 512)),), (_ts("output", (5, 512)),),
        ("s0.l0.o_proj",), (), "collective",
        input_producers=((0, "s0.l0.o_proj", "output"),),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp"))),
        stage=0, requests=("r0",),
    )

    # (a) constant_pad_nd emits strictly one ConstantPadNd node (no cat_zeros, no InplaceFillScalar).
    plan_pad = _sp_plan(tokens_global=8, input_rows=5, tp=4, sp_pad_provider="constant_pad_nd")
    rw_pad, out_pad = sequence_parallel.close_output_logical(
        (prod_node, ar_node), "s0.l0.tp_attn", plan=plan_pad, width=512, dtype="bf16", input_rows=5,
    )
    assert out_pad == "s0.l0.tp_attn.reduce_scatter"
    assert [n.op_id for n in rw_pad] == [
        "s0.l0.o_proj", "s0.l0.tp_attn.reduce_scatter.pad", "s0.l0.tp_attn.reduce_scatter",
    ]
    assert rw_pad[1].ports.materialization == Slot.of("right_padding")
    assert rw_pad[1].execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.ConstantPadNd))
    assert rw_pad[1].execution.lowering.native_kinds == (SymbolName("MemSet"), SymbolName("PadV3"))

    # (b) cat_zeros emits strictly one cat_zeros node (mutually exclusive with ConstantPadNd).
    plan_cat = _sp_plan(tokens_global=8, input_rows=5, tp=4, sp_pad_provider="cat_zeros")
    rw_cat, _ = sequence_parallel.close_output_logical(
        (prod_node, ar_node), "s0.l0.tp_attn", plan=plan_cat, width=512, dtype="bf16", input_rows=5,
    )
    assert [n.op_id for n in rw_cat] == [
        "s0.l0.o_proj", "s0.l0.tp_attn.reduce_scatter.pad", "s0.l0.tp_attn.reduce_scatter",
    ]
    assert rw_cat[1].ports.materialization == Slot.of("cat_zeros")
    assert rw_cat[1].execution.lowering.aclnn_symbol == EMPTY_SLOT
    assert rw_cat[1].execution.lowering.native_kinds == (SymbolName("ZerosLike"), SymbolName("ConcatD"))

    # (c) Aligned zero-pad (M_p == M): zero extra pad or fill launches at both SSA and physical levels.
    plan_aligned = _sp_plan(tokens_global=8, input_rows=8, tp=4)
    prod8 = replace(prod_node, logical_inputs=(_ts("x", (8, 512)),), logical_outputs=(_ts("output", (8, 512)),))
    ar8 = replace(ar_node, logical_inputs=(_ts("output", (8, 512)),), logical_outputs=(_ts("output", (8, 512)),))
    rw_eq, _ = sequence_parallel.close_output_logical(
        (prod8, ar8), "s0.l0.tp_attn", plan=plan_aligned, width=512, dtype="bf16", input_rows=8,
    )
    assert [n.op_id for n in rw_eq] == ["s0.l0.o_proj", "s0.l0.tp_attn.reduce_scatter"]
    assert sequence_parallel.emit_reduce_scatter_pad_dual_logical(
        plan=plan_aligned, op_id="pad", deps=("s0.l0.o_proj",), stage=0, layer=0,
        requests=("r0",), phase="decode", width=512, dtype="bf16", source_rows=8, target_rows=8,
    ) == ()
    shard_eq = sequence_parallel.input_shard_dual_logical(
        plan=plan_aligned, op_id="s0.sp_shard", deps=("s0.embed",), stage=0, layer=-1,
        requests=("r0",), phase="decode", width=512, dtype="bf16",
    )
    assert len(shard_eq) == 1 and shard_eq[0].semantic_kind == "barrier"

    # (d) End-to-end aligned (M=4, TP=4) emits zero pad launches, and A5 emits single PadV3 launches.
    case_a3 = compose_case("minimax-m3.1-flash", _A3, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "bf16",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1, "admission_mode": _PROBE,
    })
    sp_a3 = CanonicalOriginSpine(case_a3)
    inv_eq = sp_a3.resolve_invocation(StepRequest("decode", 1, 256, 4, scope="model", admission_mode=_PROBE))
    pl_eq = sp_a3.compile_physical_plan(inv_eq.program, inv_eq)
    rc_eq = sp_a3.evaluate(pl_eq, "model")
    assert not any(
        launch.symbol in {"MemSet", "PadV3", "Fill"} for launch in plan_launches(pl_eq, rc_eq, 0)
    )

    case_a5 = compose_case("minimax-m3.1-flash", _A5, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "bf16",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1, "admission_mode": _PROBE,
    })
    sp_a5 = CanonicalOriginSpine(case_a5)
    inv_a5 = sp_a5.resolve_invocation(StepRequest("decode", 1, 256, 1, scope="model", admission_mode=_PROBE))
    pl_a5 = sp_a5.compile_physical_plan(inv_a5.program, inv_a5)
    pl_a5.validate_executable_abis()
    rc_a5 = sp_a5.evaluate(pl_a5, "model")
    a5_pad = [launch for launch in plan_launches(pl_a5, rc_a5, 0) if launch.symbol in {"MemSet", "PadV3", "Fill"}]
    assert len(a5_pad) == 6
    assert all(launch.symbol == "PadV3" for launch in a5_pad)


def test_causal_dual_launch_lowering_uses_dimensionless_floor_tolerance() -> None:
    hw = resolve_hardware_env(_A3)
    single_floor_ms = next(
        ms for role, ms in reversed(hw.microarch.value.invocation_floors_ms) if role == "vector"
    )
    issue_ms = hw.dispatch_envelope.value.graph_task_issue_ms
    memset_work_ms, pad_work_ms = 0.010, 0.0002
    stages = (
        LeafStageSpec("padding", latency_ms=memset_work_ms, keep_empty=True),
        LeafStageSpec("pad_initialize", keep_empty=True),
        LeafStageSpec("read", latency_ms=pad_work_ms, keep_empty=True),
        LeafStageSpec("write", keep_empty=True),
    )
    edges = (
        SyncEdge("padding", "pad_initialize"),
        SyncEdge("pad_initialize", "read"),
        SyncEdge("read", "write"),
    )
    lineage = CaptureAndCalibrationLineage(
        (0, 0, 0, "sp_pad_v2b"), ("sp_pad_v2b",), "pad", "ssa_vector", cann_symbols.ConstantPadNd, "AIV",
        CaptureEligibility(True, "aclgraph_full", "aclgraph_replay"),
        TheoreticalLowerBound(0.0, 0.0, 0.0),
    )
    leaf = LeafExecutionProgram(
        (0, 0, 0, "sp_pad_v2b"), "pad", "ssa_vector", "dag", ResourceWorkTerms(), lineage,
        StreamOverlapContract(0, "compute_main"), stages=stages, sync_edges=edges,
        floor=LowerBoundFloor(minimum_ms=2.0 * single_floor_ms, provenance="hardware_invocation"),
    )
    lowered = lower_leaf_program(leaf, hw)
    assert isinstance(lowered.program, _CausalDualLaunchProgram)
    engine = Engine((Resource("die:0:stars_issue", 1.0, "ms", "fifo"),))
    done = lowered.start(engine, "sp_pad_v2b", engine.submit("start"), owner="sp_pad_v2b")
    engine.advance()
    assert done.time == pytest.approx(memset_work_ms + issue_ms + single_floor_ms, rel=1e-6)
