# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Operand bindings for attention, SharedKV, and MX matrix leaf programs."""

from collections import defaultdict
from math import prod
from pathlib import Path

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import _access_stream, _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.leaf_linkage import StorageFormat, TensorPortContract
from mindie_agent.sim.ir.leaf_program import DirectionalHbmAccess, LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    LeafKernelSpec,
    MatrixKernelSpec,
    SharedKvParams,
)
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention import ATTENTION_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.attention.leaf import qfa_query_scale
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sharedkv import SHAREDKV_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sharedkv.leaf import SCFA_IMPLEMENTATION
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.step import StepRequest
from scripts.ci.check_sim_total_typing import scan_tree

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


def _port(
    name: str, shape: tuple[int, ...], dtype: str | DTypeCode, byte_count: int, layout: StorageFormat = "ND",
) -> TensorPortContract:
    return TensorPortContract(name, layout, parse_dtype_code(dtype), shape, shape, byte_count, byte_count)


def _layout(port: TensorPortContract) -> PhysicalTensorLayout:
    return PhysicalTensorLayout(
        port.port_name, port.logical_shape, port.physical_shape, port.storage_format,
        port.dtype, port.payload_bytes, port.physical_bytes,
    )


def _op(
    family: KernelFamily, implementation: str, symbol: str, spec: LeafKernelSpec,
    inputs: tuple[TensorPortContract, ...], outputs: tuple[TensorPortContract, ...],
    *, launch_path: symbols.AbiLaunchPath = "aclnn",
) -> PhysicalKernelOp:
    binding = ResolvedAbiCapability(implementation, symbol, True, EMPTY_SLOT, launch_path, "caller", EMPTY_SLOT,
                                    abi_id=symbol)
    return PhysicalKernelOp(
        (0, 0, 0, family), (family,), family, binding,
        tuple(_layout(port) for port in inputs), tuple(_layout(port) for port in outputs),
        spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=inputs, output_ports=outputs,
    )


def _accesses(program: LeafExecutionProgram) -> dict[str, list[DirectionalHbmAccess]]:
    stages: defaultdict[str, list[DirectionalHbmAccess]] = defaultdict(list)
    for stage, _ in program.stage_runs():
        stages[stage.stage_id].extend(stage.hbm_accesses)
    return dict(stages)


def _ports(accesses: list[DirectionalHbmAccess]) -> set[Slot[PortName]]:
    return {access.operand_port for access in accesses}


def _assert_execution(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, program: LeafExecutionProgram) -> None:
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(program, hw).start(engine, op.occurrence_key[-1], engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0
    for accesses in _accesses(program).values():
        for access in accesses:
            if access.operand_port.present:
                ports = op.input_ports if access.direction == "read" else op.output_ports
                assert access.operand_port.value.value in {port.port_name for port in ports}
            assert access.aligned_bytes == access.hit_bytes + access.miss_bytes


@pytest.mark.tier0
def test_attention_binds_declared_inputs_output_and_lse() -> None:
    spec = AttentionKernelSpec(query_tokens=1, sequences=((1, 128),), return_lse=True)
    op = _op(
        "attention", "fused_infer_attention_score", symbols.FusedInferAttentionScore, spec,
        (_port("q", (1, 1, 128), "bf16", 256), _port("k", (128, 1, 128), "bf16", 32768),
         _port("v", (128, 1, 128), "bf16", 32768), _port("block_table", (1,), "int32", 4),
         _port("atten_mask", (1, 128), "bool", 128)),
        (_port("out", (1, 1, 128), "bf16", 256), _port("softmax_lse", (1, 1), "fp32", 4)),
    )
    hw = resolve_hardware_env(_A3)
    program = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
    stages = _accesses(program)
    assert _ports(stages["query"]) == {Slot.of(PortName("q"))}
    assert _ports(stages["block_table"]) == {Slot.of(PortName("block_table"))}
    assert _ports(stages["attention_mask"]) == {Slot.of(PortName("atten_mask"))}
    assert _ports(stages["key_load"]) == {Slot.of(PortName("k"))}
    assert _ports(stages["value_load"]) == {Slot.of(PortName("v"))}
    assert _ports(stages["probability_workspace_read"]) == {EMPTY_SLOT}
    assert _ports(stages["output"]) == {Slot.of(PortName("out")), Slot.of(PortName("softmax_lse"))}
    assert program.emitted_ports == op.output_ports
    _assert_execution(op, hw, program)


@pytest.mark.tier0
@pytest.mark.parametrize(("sku", "tp", "pin"), [(_A3, 1, "rc1"), (_A5, 2, "nightly")])
def test_w8a16_attention_preserves_native_activations_and_channel_metadata(sku: str, tp: int, pin: str) -> None:
    """W8A16 loads [K,N] INT8 weights and two independent native-precision N-vectors."""
    case = compose_case("qwen3-0.6b", sku, options={
        "admission_mode": _PROBE, "tp": tp, "layers": 1, "quant": "w8a16", "stack_pin": pin,
    })
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=3, context=32, scope="model")
    _, _, graph, plan = compile_origin_step(case, request)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, nodes in graph.nodes_by_rank:
        by_id = {n.op_id: n for n in nodes}
        for name in ("s0.l0.qkv", "s0.l0.o_proj"):
            assert f"{name}_quant" not in by_id
            node = by_id[name]
            assert node.quant.linear_method.value == "w8a16"
            assert node.quant.compute_dtype.value is DTypeCode.BF16
            assert not node.quant.activation_scale_format.present
    for _, kernels in plan.kernels_by_rank:
        for name in ("s0.l0.qkv", "s0.l0.o_proj"):
            op, = (k for k in kernels if k.occurrence_key[-1] == name)
            assert op.abi_binding.aclnn_symbol == symbols.WeightQuantBatchMatmulV2
            assert isinstance(op.spec, MatrixKernelSpec) and not op.spec.transpose_b
            x, w, scale, offset = op.input_ports
            # O consumes a [T,H,D] attention result viewed as [T,H*D] by GEMM.
            assert x.logical_shape[0] == 3 and prod(x.logical_shape[1:]) == op.spec.k
            capture = dict(plan.capture_declarations)[op.occurrence_key[0], name]
            assert op.spec.m == 3
            assert capture.bucket.value == 4
            assert x.physical_shape == (capture.bucket.value, op.spec.k)
            assert w.dtype is DTypeCode.INT8 and w.logical_shape == (op.spec.k, op.spec.n)
            assert (scale.port_name, offset.port_name) == ("antiquant_scale", "antiquant_offset")
            assert scale.logical_shape == offset.logical_shape == (op.spec.n,)
            assert x.dtype is scale.dtype is offset.dtype is op.output_ports[0].dtype is DTypeCode.BF16
            assert scale.payload_bytes == offset.payload_bytes == 2 * op.spec.n
            assert op.implicit_weight_scale_bytes == w.scale_bytes == 0


@pytest.mark.tier0
def test_qwen3_decode_stream_binds_packed_kv_cache() -> None:
    case = compose_case("qwen3-32b", _A5, options={"admission_mode": _PROBE, "tp": 4, "layers": 1, "quant": "bf16"})
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=4096, scope="body")
    _, env, _, plan = compile_origin_step(case, request)
    op = next(op for _, ops in plan.kernels_by_rank for op in ops if op.occurrence_key == (0, 0, 0, "s0.l0.attn"))
    program = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(op, env.hardware)
    stream, = (stage for stage, _ in program.stage_runs() if stage.stage_id == "s2_decode_stream")
    reads = [access for access in stream.hbm_accesses if access.direction == "read"]
    assert len(reads) == 2
    assert _ports(reads) == {Slot.of(PortName("kv_cache"))}
    append, = (port for port in op.input_ports if port.port_name == "kv_cache")
    assert (append.producer_op_id, append.producer_port_name) == ("s0.l0.kv_cache_store", "output")
    # A full paged-history read must not alias the just-appended tokens at offset zero.
    assert all(access.logical_bytes > append.physical_bytes for access in reads)
    for access in reads:
        history = _access_stream(op, stream, access, {})
        assert history is not None and history[2].backing_allocation == "history:0:0:s0.l0.attn:kv_cache"


@pytest.mark.tier0
def test_qfa_binds_each_declared_scale_plane() -> None:
    spec = AttentionKernelSpec(
        variant="gqa_mxfp8_qfa", phase="prefill", query_tokens=2, sequences=((2, 512),),
        num_q_heads=4, num_kv_heads=2, kv_layout="PA_NZ", kv_dtype=DTypeCode.MXFP8, fa_quant_mode="mxfp8_qfa",
    )
    layout, shape = qfa_query_scale(2, 4, 2, 128, 2)
    assert (layout, shape) == ("N2TGD", (2, 2, 2, 2, 2))
    op = _op(
        "attention", "qfa_mxfp8_n2tgd", symbols.QuantFlashAttn, spec,
        (_port("query", (2, 4, 128), "fp8_e4m3", 1024), _port("query_scale", shape, "fp8_e8m0", prod(shape), layout),
         _port("key", (512, 2, 128), "fp8_e4m3", 131072), _port("value", (512, 2, 128), "fp8_e4m3", 131072),
         _port("k_descale", (512, 2, 4), "fp8_e8m0", 4096), _port("v_descale", (16, 2, 128), "fp8_e8m0", 4096)),
        (_port("attn_out", (2, 4, 128), "bf16", 2048),),
    )
    hw = resolve_hardware_env(_A5)
    program = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(op, hw)
    stages = _accesses(program)
    assert _ports(stages["query"]) == {Slot.of(PortName("query")), Slot.of(PortName("query_scale"))}
    assert _ports(stages["key_load"]) == {Slot.of(PortName(name)) for name in ("key", "k_descale")}
    assert _ports(stages["value_load"]) == {Slot.of(PortName(name)) for name in ("value", "v_descale")}
    assert _ports(stages["output"]) == {Slot.of(PortName("attn_out"))}
    _assert_execution(op, hw, program)


@pytest.mark.tier0
def test_sharedkv_preserves_gather_and_scratch_identities() -> None:
    spec = AttentionKernelSpec(
        variant="sharedkv", phase="prefill", query_tokens=2, sequences=((2, 128),), num_q_heads=4,
        window_size=64, kv_layout="ND", sharedkv=Slot.of(SharedKvParams(64, 32, 1, cmp_ratio=4.0)),
    )
    op = _op(
        "sharedkv", SCFA_IMPLEMENTATION, "SparseAttnSharedkv", spec,
        (_port("q", (2, 4, 128), "bf16", 2048), _port("ori_kv", (64, 128), "bf16", 16384),
         _port("cmp_kv", (32, 128), "bf16", 8192), _port("cmp_sparse_indices", (32,), "int64", 256),
         _port("sinks", (4,), "fp32", 16)),
        (_port("out", (2, 4, 128), "bf16", 2048),), launch_path="vllm_ascend_csrc",
    )
    hw = resolve_hardware_env(_A3)
    program = SHAREDKV_DESCRIPTOR.kernel.build_program(op, hw)
    stages = _accesses(program)
    assert _ports(stages["gather0"]) == {Slot.of(PortName("cmp_kv")), Slot.of(PortName("cmp_sparse_indices"))}
    assert _ports(stages["sinks0"]) == {Slot.of(PortName("sinks"))}
    assert _ports(stages["qk_load"]) == {Slot.of(PortName("q")), Slot.of(PortName("ori_kv")), EMPTY_SLOT}
    assert _ports(stages["pv_load"]) == {Slot.of(PortName("ori_kv")), EMPTY_SLOT}
    assert _ports(stages["publish0"]) == _ports(stages["scores"]) == {EMPTY_SLOT}
    assert _ports(stages["accum_store"]) == {Slot.of(PortName("out")), EMPTY_SLOT}
    _assert_execution(op, hw, program)


@pytest.mark.tier0
def test_mx_matrix_binds_panels_scales_and_direct_output() -> None:
    spec = MatrixKernelSpec(m=128, n=256, k=1024, dtype_a=DTypeCode.MXFP8, dtype_b=DTypeCode.MXFP8,
                            compute_dtype=DTypeCode.MXFP8, transpose_b=True, tile_k=256)
    op = _op(
        "mx_quant_matrix", "mxfp8_gemm", symbols.QuantMatmulV5, spec,
        (_port("x1", (128, 1024), "mxfp8", 131072), _port("x2", (256, 1024), "mxfp8", 262144),
         _port("x1_scale", (128, 32), "e8m0", 4096), _port("x2_scale", (256, 32), "e8m0", 8192)),
        (_port("y", (128, 256), "bf16", 65536),),
    )
    hw = resolve_hardware_env(_A5)
    program = MX_QUANT_MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    assert program.tile_waves
    stages = _accesses(program)
    assert {access.operand_port for accesses in stages.values() for access in accesses if access.direction == "read"} == {
        Slot.of(PortName(name)) for name in ("x1", "x2", "x1_scale", "x2_scale")
    }
    assert _ports(stages["fixpipe"]) == {Slot.of(PortName("y"))}
    _assert_execution(op, hw, program)


@pytest.mark.tier0
def test_flat_quant_binds_activation_and_kronecker_factors() -> None:
    spec = MatrixKernelSpec(m=2, n=1, k=64, dtype_a=DTypeCode.BF16)
    op = _op(
        "mx_quant_matrix", symbols.FlatQuantV2, symbols.FlatQuantV2, spec,
        (_port("x", (2, 64), "bf16", 256), _port("p1", (8, 8), "bf16", 128), _port("p2", (8, 8), "bf16", 128)),
        (_port("y", (2, 64), "int4", 64), _port("scale", (2,), "fp32", 8)),
    )
    hw = resolve_hardware_env(_A5)
    program = MX_QUANT_MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    stages = _accesses(program)
    assert _ports(stages["gm_read"]) == {Slot.of(PortName(name)) for name in ("x", "p1", "p2")}
    _assert_execution(op, hw, program)


# The whole-tree semantic index takes about 185 s on the ARM CPU runner.
@pytest.mark.tier1
@pytest.mark.case_timeout(300)
def test_dense_leaf_has_zero_ast_typing_debt() -> None:
    root = Path(__file__).resolve().parents[3]
    dense = "mindie_agent/sim/prediction/operators/matrix/dense_leaf.py"
    scan = scan_tree(root)
    assert dense in scan.files
    assert [finding for finding in scan.findings if finding.path == dense] == []
