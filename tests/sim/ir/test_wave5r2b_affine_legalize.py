# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5R2b bit-affine laws and physical lowering regressions."""

import os
from dataclasses import replace
from itertools import product
from math import prod
from typing import Literal

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.graph_rewrite import (
    affine_leaf_spec,
    bind_affine_transfer,
    validate_affine_contraction_logical,
)
from mindie_agent.sim.hub.lowering import (
    ROPE_PRECOMPUTE_SYMBOL,
    _compile_rank,
    _kernel_companions,
    _rank_inputs,
    _uses_1d_text_rope,
    companion_parent_id,
    compile_logical_program,
    project_logical_nodes,
)
from mindie_agent.sim.ir.affine_legalize import (
    AbsorbedByFusedKernelWitness,
    AffinePortRealization,
    AffinePortReference,
    AffineTransfer,
    AliasZeroCopyWitness,
    AuthorizedBitRegion,
    BitAffineLayout,
    ConsumerPortContract,
    ExplicitCapabilityGap,
    MaterializeGlueOpWitness,
    check_alignment_bits,
    check_authorized_bit_region,
    check_write_injective,
    is_dense_bit_affine_map,
    is_dense_bits,
    legalize_affine_edge,
)
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ResolvedAbiCapability,
    canonical_sha256,
    parse_dtype_code,
)
from mindie_agent.sim.ir.conservation import (
    BitAffineIndexMap,
    StepBoundary,
    admit_logical_graph,
    derive_source_obligation_ledger,
)
from mindie_agent.sim.ir.domain_types import NodeId, PortName, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    FusionBoundaryDeclaration,
    LogicalOpAttributes,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpFusionContract
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.execution.submission import is_zero_kernel_view
from mindie_agent.sim.prediction.operators.vector.leaf import VectorPhysicsKernel
from mindie_agent.sim.prediction.rewrite import RewrittenStep
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout
from tests.profiler.live_npu_bench_support import require_live_npu

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_SFA_PAGED_INPUTS = frozenset({"key", "value", "key_rope", "sparse_indices"})
_SFA_FLOAT_INPUTS = frozenset({"query", "query_rope", "key", "value", "key_rope"})
_SFA_INT_INPUTS = frozenset({"sparse_indices", "block_table", "actual_seq_lengths_kv"})
_CACHE_WRITE_PORTS = frozenset({"k_cache", "ckv_cache"})
_CUSTOM_SFA_RELEASES = frozenset({StackReleasePin.ASCEND_NIGHTLY.value, "26.2.rc1"})


def _layout_to_bit_affine(layout: TensorLayout, dtype: str) -> BitAffineIndexMap:
    elem_bits = round(dtype_bytes(dtype) * 8)
    return BitAffineIndexMap(
        layout.shape,
        layout.offset * elem_bits,
        tuple(s * elem_bits for s in layout.strides),
        elem_bits,
    )


def _is_contiguous_slice(layout: TensorLayout) -> bool:
    if not layout.shape or prod(layout.shape) == 0:
        return True
    elem_bits = 8
    idx = BitAffineIndexMap(
        layout.shape,
        layout.offset * elem_bits,
        tuple(s * elem_bits for s in layout.strides),
        elem_bits,
    )
    return is_dense_bit_affine_map(idx)


def sparse_attention_affine_port(
    caller: str, sku: str, port: str, layout: TensorLayout, *,
    format_name: str, dtype: str, release: str, consumer_field: str = "",
    write_target: Slot[AffinePortReference] = EMPTY_SLOT, operand_port: str = "",
) -> Slot[AffinePortRealization]:
    """Construct an ``AffinePortRealization`` matching the SFA operator ND policy."""
    if sku not in {"A2", "A3", "A5"} or format_name != "ND" or not layout.elements:
        return EMPTY_SLOT
    index = Slot.of(_layout_to_bit_affine(layout, dtype))
    if caller == cann_symbols.KvRmsNormRopeCacheV2:
        if port not in _CACHE_WRITE_PORTS or dtype not in {"bf16", "fp16"} or not write_target.present:
            return EMPTY_SLOT
        return Slot.of(AffinePortRealization(
            consumer_field or port, index, index, required_dtype=parse_dtype_code(dtype),
            intent="view_write", write_target=write_target, operand_port=operand_port,
        ))
    if not ((port in _SFA_FLOAT_INPUTS and dtype in {"bf16", "fp16"}) or (port in _SFA_INT_INPUTS and dtype == "int32")):
        return EMPTY_SLOT
    if caller == cann_symbols.SparseFlashAttention and release.split(".")[:2] == ["9", "3"]:
        accepts_strided = port in _SFA_PAGED_INPUTS
    elif caller == cann_symbols.SparseFlashAttentionVllm and release in _CUSTOM_SFA_RELEASES:
        accepts_strided = False
    else:
        return EMPTY_SLOT
    as_strided = (
        caller == cann_symbols.SparseFlashAttentionVllm and sku == "A5" and port in {"key", "value"}
        and not layout.is_contiguous
        and not _is_contiguous_slice(layout)
    )
    return Slot.of(AffinePortRealization(
        consumer_field or port, index, accepts_strided=accepts_strided,
        materialize_as_strided=as_strided, operand_port=operand_port,
    ))

_LAYOUT = BitAffineLayout("allocation", 16384, 256, 0, (1, 128), (4096, 16), 16, DTypeCode.BF16)
_AUTH = AuthorizedBitRegion("producer", "payload", 3, 0, 16384)
_CONSUMER = ConsumerPortContract("consumer", "x", DTypeCode.BF16, 16)
_A5 = "Ascend950DT_9582"
_STEP = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=128, scope="model")


@pytest.mark.parametrize(("shape", "strides", "dense"), [
    ((1, 128), (4096, 16), True),
    ((2, 128), (4096, 16), False),
    ((1, 8, 64), (16384, 2048, 16), False),
    ((2, 1, 4), (64, -1000, 16), True),
    ((1, 0, 4), (-128, 512, 0), True),
    ((1,), (-32,), True),
    ((), (), True),
])
def test_dense_bits(shape, strides, dense):
    assert is_dense_bits(shape, strides, 16) is dense
    if 0 not in shape:
        assert is_dense_bit_affine_map(BitAffineIndexMap(shape, 0, strides, 16)) is dense


def test_bit_region_and_alignment():
    reversed_view = replace(_LAYOUT, offset_bits=48, shape=(3,), strides_bits=(-16,))
    auth = replace(_AUTH, start_bits=16, end_bits=64)
    assert reversed_view.bit_offset((2,)) == 16
    assert reversed_view.bit_offset((0,)) == 48
    assert check_authorized_bit_region(reversed_view, auth)
    assert not check_authorized_bit_region(reversed_view, replace(auth, start_bits=17))
    assert not check_authorized_bit_region(reversed_view, replace(auth, end_bits=63))
    empty = replace(reversed_view, shape=(0,), offset_bits=100_000)
    assert check_authorized_bit_region(empty, auth)
    assert not check_authorized_bit_region(empty, replace(auth, start_bits=-1))
    assert not check_authorized_bit_region(empty, replace(auth, end_bits=empty.alloc_bits + 1))
    assert check_alignment_bits(reversed_view, 16)
    assert not check_alignment_bits(reversed_view, 32)
    assert not check_alignment_bits(replace(reversed_view, alloc_align_bits=8), 16)
    assert not check_alignment_bits(reversed_view, 0)


def test_write_injectivity_matches_interval_enumeration():
    # Includes gaps in the lower-axis span and interleaved, injective views.
    shape = (3, 2, 2)
    coordinates = tuple(product(*(range(extent) for extent in shape)))
    for strides in product(range(-6, 7), repeat=3):
        layout = replace(_LAYOUT, shape=shape, strides_bits=strides, elem_bits=2)
        starts = sorted(layout.bit_offset(index) for index in coordinates)
        expected = all(after - before >= layout.elem_bits for before, after in zip(starts, starts[1:], strict=False))
        assert check_write_injective(layout) is expected, strides
    huge = replace(_LAYOUT, shape=(1_000_000, 128), strides_bits=(2048, 16))
    assert check_write_injective(huge)
    assert not check_write_injective(replace(huge, strides_bits=(0, 16)))


def test_legalization_order_and_witnesses():
    assert isinstance(legalize_affine_edge(_LAYOUT, _AUTH, _CONSUMER), AliasZeroCopyWitness)
    strided = replace(_LAYOUT, shape=(3, 128))
    assert legalize_affine_edge(strided, _AUTH, _CONSUMER) == MaterializeGlueOpWitness(
        "Slice", DTypeCode.BF16, DTypeCode.BF16, "non_dense_strided_view",
    )
    assert isinstance(legalize_affine_edge(strided, _AUTH, replace(_CONSUMER, accepts_strided=True)),
                      AliasZeroCopyWitness)
    cast = replace(_CONSUMER, required_dtype=DTypeCode.FP32)
    assert legalize_affine_edge(strided, _AUTH, cast) == MaterializeGlueOpWitness(
        "Cast", DTypeCode.BF16, DTypeCode.FP32, "dtype_conversion",
    )
    for fused in ("split_qkv_rmsnorm_rope", "QuantBatchMatmulV3", "AddRmsNormDynamicQuant"):
        absorbed = replace(cast, absorbed_by_fused_op_id=fused, absorbed_conversion="boundary_conversion")
        assert legalize_affine_edge(strided, _AUTH, absorbed) == AbsorbedByFusedKernelWitness(
            fused, "boundary_conversion",
        )
        assert legalize_affine_edge(strided, replace(_AUTH, end_bits=4096), absorbed) == ExplicitCapabilityGap(
            "out_of_authorized_bit_region",
        )
        broadcast = replace(strided, strides_bits=(0, 16))
        assert legalize_affine_edge(broadcast, _AUTH, replace(absorbed, writable=True)) == ExplicitCapabilityGap(
            "non_injective_write_broadcast",
        )
    assert legalize_affine_edge(strided, _AUTH, replace(cast, abi_supported=False),
                                cann_version="9.3", sku="A5") == ExplicitCapabilityGap(
        "unsupported_consumer_abi", "9.3", "A5",
    )
    nibble = replace(_LAYOUT, shape=(2,), strides_bits=(4,), offset_bits=4, elem_bits=4, dtype=DTypeCode.INT4)
    byte_abi = replace(_CONSUMER, required_dtype=DTypeCode.INT4, required_align_bits=8)
    assert isinstance(legalize_affine_edge(nibble, _AUTH, replace(byte_abi, required_align_bits=4)),
                      AliasZeroCopyWitness)
    assert legalize_affine_edge(nibble, _AUTH, byte_abi) == MaterializeGlueOpWitness(
        "ContiguousTensorMove", DTypeCode.INT4, DTypeCode.INT4, "unaligned_bit_offset",
    )


def _op(op_id, family, shape, *, deps=(), dtype="bf16", layout="ND", source_layout=EMPTY_SLOT):
    dtype_code = parse_dtype_code(dtype)
    byte_count = round(prod(shape) * dtype_bytes(dtype)) if shape else 0
    tensor = TensorSpec("output", shape, dtype_code, byte_count)
    return LogicalOpNode(
        op_id,
        family,
        -1,
        "decode",
        (tensor,),
        (tensor,),
        tuple(deps),
        (),
        family,
        logical_attrs=LogicalOpAttributes(view=Slot.of(True)) if layout == "strided" else LogicalOpAttributes(),
        ports=OpPortContract(source_layout=source_layout),
    )


def _prepare(nodes: tuple[LogicalOpNode, ...]):
    return _rank_inputs(0, nodes)


def test_affine_view_cannot_exceed_declared_storage_bytes():
    layout = TensorLayoutDeclaration(Slot.of((1, 2)), (4, 1), Slot.of((1, 4)))
    source = replace(_op("source", "elementwise", (1, 2)), ports=OpPortContract(
        materialized=Slot.of(True),
        tensor_outputs=(TensorGeometry(PortName("output"), layout=Slot.of(layout), storage_bytes=Slot.of(4)),),
    ))
    view = _op("slice", "slice_view", (1, 1), deps=("source",), source_layout=Slot.of(
        replace(layout, shape=Slot.of((1, 1)), offset=2),
    ))
    with pytest.raises(ModelingError, match="affine_legalization:slice:out_of_authorized_bit_region"):
        _prepare((source, view))


def test_cast_from_unmaterialized_zero_byte_alias_view_is_legalized():
    layout = TensorLayoutDeclaration(Slot.of((1, 2)), (2, 1), Slot.of((1, 2)))
    source = replace(_op("source", "elementwise", (1, 2)), ports=OpPortContract(
        materialized=Slot.of(True),
        tensor_outputs=(TensorGeometry(PortName("output"), layout=Slot.of(layout), storage_bytes=Slot.of(4)),),
    ))
    view = replace(_op("view", "tensor_view", (1, 2), deps=("source",), source_layout=Slot.of(layout)), ports=OpPortContract(
        materialized=Slot.of(False),
        source_layout=Slot.of(layout),
        tensor_outputs=(TensorGeometry(PortName("output"), layout=Slot.of(layout), storage_bytes=Slot.of(0)),),
    ))
    cast_op = _op("cast", "cast", (1, 2), deps=("view",), dtype="fp32")
    prepared = _prepare((source, view, cast_op))
    assert "view" not in prepared.executable_edges
    assert "cast" in prepared.affine_glue
    assert prepared.affine_glue["cast"].kind == "Cast"


@pytest.mark.parametrize(("shape", "storage", "strides", "dense"), [
    ((1, 128), (1, 256), (256, 1), True),
    ((2, 128), (2, 256), (256, 1), False),
    ((1, 8, 64), (1, 8, 128), (1024, 128, 1), False),
])
def test_host_and_physical_affine_lowering(shape, storage, strides, dense):
    source_layout = TensorLayoutDeclaration(Slot.of(shape), strides, Slot.of(storage))
    source = _op("source", "view", storage)
    view = _op("slice", "slice_view", shape, deps=("source",), layout="strided", source_layout=Slot.of(source_layout))
    cast = _op("cast", "cast", shape, deps=("slice",), dtype="fp32")
    assert is_zero_kernel_view(view) is dense
    assert is_zero_kernel_view(replace(view, semantic_kind="tensor_view")) is dense
    assert not is_zero_kernel_view(replace(view, ports=OpPortContract()))
    int4_tensor = TensorSpec("x", shape, DTypeCode.INT4, 0)
    assert not is_zero_kernel_view(replace(
        view,
        logical_inputs=(int4_tensor,),
        logical_outputs=(int4_tensor,),
        ports=OpPortContract(source_layout=Slot.of(replace(source_layout, offset=1))),
    ))
    assert not is_zero_kernel_view(replace(view, ports=replace(view.ports, materialized=Slot.of(True))))
    assert not is_zero_kernel_view(replace(view, quant=replace(view.quant, output_format=Slot.of(DTypeCode.FP32))))
    overrun = replace(view, ports=replace(view.ports, source_layout=Slot.of(replace(source_layout, offset=10000))))
    with pytest.raises(ModelingError, match="out_of_authorized_bit_region"):
        _prepare((source, overrun, cast))
    entry = (source, view, cast)
    prepared = _prepare(entry)
    assert ("slice" in prepared.executable_edges) is not dense
    assert prepared.affine_glue["cast"].kind == "Cast"

    case = compose_case("qwen3-8b", _A5, options={"admission_mode": _PROBE, "layers": 1, "tp": 1})
    _, env, graph, plan = compile_origin_step(case, _STEP)
    kernels = tuple(_compile_rank(
        0, (), plan.hardware_env, env.stack_policy, env.abi_snapshot, DefaultAbiCapabilityResolver(),
        graph, Topology(case.machine, case.runtime.parallel), plan.feature_plan,
        case, (), prepared=prepared, prepared_replica=0,
    ))
    assert tuple(kernel.abi_binding.aclnn_symbol for kernel in kernels) == (
        (cann_symbols.Cast,) if dense else ("aclnnSlice", cann_symbols.Cast)
    )
    if not dense:
        assert kernels[0].abi_binding.device_kernel_expansion == ("Slice",)
        assert kernels[1].input_ports[0].producer_op_id == "slice"
        slice_leaf = VectorPhysicsKernel().build_program(kernels[0], plan.hardware_env)
        assert slice_leaf.total_work.hbm_read_bytes > 0 and slice_leaf.total_work.hbm_write_bytes > 0


@pytest.mark.parametrize(("family", "dtype", "symbol", "conversion"), [
    ("slice_view", "bf16", "split_qkv_rmsnorm_rope_simt_kernel", "Slice"),
    ("cast", "fp32", cann_symbols.QuantBatchMatmulV3, "Cast"),
    ("cast", "fp32", cann_symbols.AddRmsNormDynamicQuant, "Cast"),
])
def test_rank_elides_only_conversions_owned_by_a_joint_abi(family, dtype, symbol, conversion):
    shape, storage = (2, 128), (2, 256)
    source = _op("source", "view", storage)
    declaration = TensorLayoutDeclaration(Slot.of(shape), (256, 1), Slot.of(storage))
    glue = _op("conversion", family, shape, deps=("source",), dtype=dtype, source_layout=Slot.of(declaration))
    boundary = FusionBoundaryDeclaration(native=Slot.of(SymbolName(symbol)), replaced_occurrences=("conversion", "fused"))
    fused = replace(_op("fused", "elementwise", shape, deps=("source",)), execution=OpExecutionContract(
        fusion=OpFusionContract(fusion_boundary=Slot.of(boundary)),
    ))
    absorbed = _prepare((source, glue, fused))
    assert absorbed.absorbed_conversions == {"fused": (AbsorbedByFusedKernelWitness("fused", conversion),)}
    assert "conversion" not in absorbed.executable_edges

    consumer = _op("other", "elementwise", shape, deps=("conversion",))
    shared = _prepare((source, glue, fused, consumer))
    assert shared.affine_glue["conversion"].kind == conversion
    assert "conversion" in shared.executable_edges


def test_a3_collective_companion_splits_aiv_host_vs_aicpu():
    case = compose_case("qwen3-8b", "a3", options={"admission_mode": _PROBE, "tp": 2, "layers": 1})
    _, _, _, plan = compile_origin_step(case, _STEP)
    kernels = tuple(op for _, rank in plan.kernels_by_rank for op in rank)
    assert plan.hardware_env.soc_arch == "A3"
    allreduce = next(op for op in kernels if op.family == "allreduce")
    assert allreduce.abi_binding.hccl_expansion_mode.value == "AIV"
    assert tuple(_kernel_companions(allreduce, plan.hardware_env, uses_1d_text_rope=True)) == (allreduce,)
    assert all("aicpukernel" not in op.abi_binding.aclnn_symbol.casefold() for op in kernels)
    assert companion_parent_id(allreduce) == allreduce.occurrence_key[-1]

    host_collective = replace(allreduce, abi_binding=replace(allreduce.abi_binding, hccl_expansion_mode=Slot.of("HOST")))
    assert tuple(_kernel_companions(host_collective, plan.hardware_env, uses_1d_text_rope=True)) == (host_collective,)

    aicpu_collective = replace(allreduce, abi_binding=replace(allreduce.abi_binding, hccl_expansion_mode=Slot.of("AI_CPU")))
    companion, primary = tuple(_kernel_companions(aicpu_collective, plan.hardware_env, uses_1d_text_rope=True))
    assert companion.family == "aicpu_comm"
    assert companion.occurrence_key == (*allreduce.occurrence_key[:3], f"{allreduce.occurrence_key[-1]}.aicpu_comm")
    assert companion.abi_binding.implementation_id == "aicpu_comm_companion"
    assert companion.abi_binding.aclnn_symbol == "allreduceAicpuKernel"
    assert companion.abi_binding.device_kernel_expansion == ("allreduceAicpuKernel",)
    assert companion_parent_id(companion) == allreduce.occurrence_key[-1]
    assert primary.spec.aicpu_launch_externalized is True
    assert primary.abi_binding.device_kernel_expansion == ("hcom_allReduce_",)
    assert companion.occurrence_key[-1] in primary.control_deps


@pytest.mark.parametrize(("model", "count"), [
    ("qwen3-8b", 4), ("qwen3-32b", 4), ("qwen3-30b-a3b", 4),
    ("qwen3.5-27b", 0), ("qwen3.6-27b", 0), ("qwen3.8-27b", 0), ("gemma-4-26b-a4b", 0),
])
def test_rope_companion_in_catalog_plans(model, count):
    case = compose_case(model, _A5, options={"admission_mode": _PROBE, "language_model_only": True, "tp": 1, "layers": 4})
    _, _, _, plan = compile_origin_step(case, _STEP)
    plan.validate_executable_abis()
    kernels = {op.occurrence_key[-1]: op for _, rank in plan.kernels_by_rank for op in rank}
    companions = tuple(op for op in kernels.values() if op.abi_binding.aclnn_symbol == ROPE_PRECOMPUTE_SYMBOL)
    assert len(companions) == count
    if model in {"qwen3.5-27b", "qwen3.6-27b"}:
        assert any(op.abi_binding.device_kernel_expansion == ("AddRmsNorm",) for op in kernels.values())
        assert any(
            op.occurrence_key[-1].endswith(".gamma_shift") and op.abi_binding.abi_id == cann_symbols.Adds
            for op in kernels.values()
        )
        assert all(op.abi_binding.aclnn_symbol != cann_symbols.GemmaRmsNorm for op in kernels.values())
    for companion in companions:
        parent = kernels[companion_parent_id(companion)]
        assert companion.occurrence_key[-1] in parent.control_deps
        mrope = replace(parent, semantics=Slot.of(RotaryPositionalSemantics(
            "mrope_3d", 128, (48, 40, 40), "cached_cos_sin_index",
        )))
        assert tuple(_kernel_companions(mrope, plan.hardware_env, uses_1d_text_rope=True)) == (mrope,)
        simt = replace(parent, capture_mode="eager", abi_binding=replace(
            parent.abi_binding, aclnn_symbol="split_qkv_rmsnorm_rope_simt_kernel",
        ))
        assert [op.abi_binding.aclnn_symbol for op in _kernel_companions(
            simt, plan.hardware_env, uses_1d_text_rope=True,
        )] == [ROPE_PRECOMPUTE_SYMBOL, simt.abi_binding.aclnn_symbol]
    assert not _uses_1d_text_rope(replace(case.model, catalog_facts=(
        ("rope_parameters", {"mrope_interleaved": False}),
    )))


@pytest.mark.parametrize("chip", ["a2", "a3", _A5])
def test_unit_offset_rms_abi_on_each_ascend_architecture(chip):
    case = compose_case("qwen3-8b", chip, options={"admission_mode": _PROBE, "tp": 1, "layers": 1})
    _, env, graph, plan = compile_origin_step(case, _STEP)
    resolver = DefaultAbiCapabilityResolver()
    families: tuple[Literal["rmsnorm", "add_rmsnorm"], ...] = ("rmsnorm", "add_rmsnorm")
    for family in families:
        node = LogicalOpNode("norm", family, 0, "decode", (), (), (), (), "none", logical_attrs=LogicalOpAttributes(
            norm_weight_offset=Slot.of(1.0),
        ))
        abi = resolver.resolve_abi(
            logical_op=node, hw=plan.hardware_env, cann_abi_snapshot=env.abi_snapshot,
            stack_policy=env.stack_policy, quant_binding=graph.checkpoint_quant.layer_bindings[0],
            requested_layout="ND",
        )
        assert abi.implementation_id == "add_rmsnorm"
        assert abi.aclnn_symbol == cann_symbols.AddRmsNorm == "aclnnAddRmsNorm"
        assert abi.device_kernel_expansion == ("AddRmsNorm",)


def _realization(op, *ports):
    return replace(op, ports=replace(op.ports, affine_realizations=ports))


def _bit_view(shape, strides, offset=0, bits=16):
    return Slot.of(BitAffineIndexMap(shape, offset, strides, bits))


@pytest.mark.parametrize(("shape", "strides", "offset", "intent", "kinds"), [
    ((2, 5), (80, 16), 0, "auto", ()),
    ((3, 2), (80, 16), 16, "auto", ("Slice",)),
    ((4, 2), (80, 16), 16, "slice", ("Slice",)),
    ((5, 4), (16, 80), 0, "auto", ("Transpose",)),
    ((3, 2), (16, 80), 16, "auto", ("Slice", "Transpose")),
    ((2, 5), (80, 16), 0, "dense_copy", ("TensorMove",)),
])
def test_typed_affine_rank_realizations(shape, strides, offset, intent, kinds):
    source = _op("input", "view", (4, 5))
    consumer = _realization(_op("use", "cast", shape, deps=("input",), dtype="fp32"),
                            AffinePortRealization("output", _bit_view(shape, strides, offset), intent=intent))
    prepared = _prepare((source, consumer))
    assert tuple(transfer.kind for transfer in prepared.affine.transfers.values()) == kinds
    verdict = prepared.affine.verdicts["use", "output"]
    if kinds:
        assert isinstance(verdict, MaterializeGlueOpWitness)
        assert tuple(stage.kind for stage in verdict.before_stages) == kinds
        assert not verdict.after_stages
        last = tuple(prepared.affine.transfers)[-1]
        assert prepared.executable_edges["use"][0] == (last,)
        assert prepared.affine.transfers[last].destination.shape == shape
    else:
        assert isinstance(verdict, AliasZeroCopyWitness)
        assert verdict.auth.producer_port_name == "output"
        assert verdict.layout.shape == shape
    if kinds == ("Slice", "Transpose"):
        sliced, transposed = prepared.affine.transfers.values()
        assert sliced.destination.shape == (2, 3)
        assert transposed.source.strides_bits == (16, 48)
        assert transposed.source.alloc_id == sliced.destination.alloc_id


def test_typed_affine_named_ports_and_copy_cache():
    source = replace(_op("input", "view", (4, 5)), ports=OpPortContract(
        tensor_outputs=(TensorGeometry(PortName("payload")), TensorGeometry(PortName("residual"))),
    ))
    ports = tuple(PortBindingRecord(NodeId("input"), PortName(name)) for name in ("payload", "residual"))
    consumer = replace(_op("first", "add", (4, 5), deps=("input",)), ports=OpPortContract(input_bindings=Slot.of(ports)))
    declaration = AffinePortRealization("residual", intent="dense_copy", shared_temporary="packed_residual")
    first = _realization(consumer, declaration)
    second = replace(first, op_id="second")
    different_view = _realization(replace(first, op_id="view"), replace(
        declaration, source=_bit_view((1, 5), (80, 16), 80),
    ))
    different_destination = _realization(replace(first, op_id="alignment"), replace(declaration, required_align_bits=32))
    different_epoch = replace(first, op_id="epoch", capture=Slot.of(PhysicalCaptureDeclaration(epoch=1)))
    different_stream = replace(first, op_id="stream", stream="copy")
    entry = (source, first, second, different_view, different_destination, different_epoch, different_stream)
    prepared = _prepare(entry)
    bindings = prepared.affine.inputs
    assert bindings["first"][0]["output"] == "payload"
    assert bindings["first"][1]["producer"] == bindings["second"][1]["producer"]
    assert len(prepared.affine.transfers) == 5
    assert len({bindings[op.op_id][1]["producer"] for op in entry[1:]}) == 5
    assert canonical_sha256(first.ports) != canonical_sha256(replace(second, ports=consumer.ports).ports)


def test_typed_affine_destination_view_preserves_allocation_and_version():
    source = _op("input", "view", (2, 3))
    target = replace(_op("target", "view", (4, 5)), ports=OpPortContract(tensor_outputs=(
        TensorGeometry(PortName("target"), data_version=Slot.of(7)),
    )))
    declaration = AffinePortRealization(
        "output", destination=_bit_view((2, 3), (80, 16), 16), intent="view_write",
        write_target=Slot.of(AffinePortReference("target", "target", Slot.of(7))),
    )
    consumer = _realization(_op("write", "add", (2, 3), deps=("input", "target")), declaration)
    prepared = _prepare((source, target, consumer))
    (prefix_id, prefix), (write_id, transfer) = prepared.affine.transfers.items()
    assert prefix.kind == "TensorMove"
    assert prepared.affine.inputs["write"][0]["producer"] == prefix_id
    assert prepared.affine.inputs[write_id][0]["producer"] == "write"
    assert prepared.affine.inputs[write_id][0]["state_version"] == 1
    assert transfer.source.alloc_id == prefix.destination.alloc_id
    assert transfer.kind == "ViewCopy"
    assert transfer.destination.alloc_id == "target.target"
    assert transfer.destination.offset_bits == 16
    assert transfer.destination.strides_bits == (80, 16)
    assert transfer.destination_version == 8
    assert prepared.values[write_id][0]["state_version"] == 8
    with pytest.raises(ModelingError, match="affine_stale_producer_version"):
        _prepare((source, target, consumer, replace(consumer, op_id="stale")))
    overlapping = replace(declaration, destination=_bit_view((2, 3), (0, 16)))
    with pytest.raises(ModelingError, match="invalid_affine_write_region"):
        _prepare((source, target, _realization(consumer, overlapping)))


def test_view_copy_waits_for_readers_of_backing_version_across_streams():
    source = _op("source", "view", (2, 3))
    target = replace(_op("target", "elementwise", (4, 5)), ports=OpPortContract(tensor_outputs=(
        TensorGeometry(PortName("output"), data_version=Slot.of(7)),
    )))
    alias = replace(_op("alias", "view", (4, 5), deps=("target",)), ports=OpPortContract(materialized=Slot.of(False)))
    reader = replace(_op("reader", "elementwise", (4, 5), deps=("alias",)), stream="reader")
    copied = _realization(replace(reader, op_id="copied", data_deps=("target",)),
                          AffinePortRealization("output", intent="dense_copy"))
    owner = replace(_op("writer", "add", (2, 3), deps=("source", "target")), ports=OpPortContract(
        control_edges=Slot.of((ControlEdgeRecord(NodeId("target")),)),
    ))
    writer = _realization(owner, AffinePortRealization(
        "output", destination=_bit_view((2, 3), (80, 16), 16), intent="view_write",
        write_target=Slot.of(AffinePortReference("target", "output", Slot.of(7))),
    ))
    prepared = _prepare((source, target, alias, reader, copied, writer))
    copy_id, temporary_id, write_id = prepared.affine.transfers
    assert prepared.affine.inputs["writer"][0]["producer"] == temporary_id
    assert prepared.executable_edges[write_id][0] == ("writer", "target")
    assert prepared.affine.transfers[write_id].destination_version == 8
    assert "target" in prepared.executable_edges[write_id][0]
    assert set(prepared.executable_edges[write_id][1]) == {"reader", copy_id}
    assert {event.event_id for event in prepared.overlaps[write_id].wait_events} >= {"r0:reader", f"r0:{copy_id}"}


@pytest.mark.parametrize(("sku", "key_kind"), [("A3", "Slice"), ("A5", "AsStrided")])
def test_paired_cache_realizations_follow_formal_port_order(sku, key_kind):
    pages, page_size, nope, rope = 3, 128, 512, 64
    pitch = page_size * (nope + rope)
    offset = 0 if sku == "A3" else pitch - rope
    allocation = (pitch * (pages + 1),)
    pool = _op("pool", "view", allocation)
    key = TensorLayout((pages, page_size, 1, nope), (pitch, nope, nope, 1), offset, allocation)
    key_rope = TensorLayout(
        (pages, page_size, 1, rope), (pitch, rope, rope, 1), offset + page_size * nope, allocation,
    )
    ops = [pool]
    owner = pool.op_id
    key_port, rope_port = "output", "output"
    if sku == "A3":
        target = Slot.of(AffinePortReference(pool.op_id, "output", Slot.of(0)))
        writes = tuple(sparse_attention_affine_port(
            cann_symbols.KvRmsNormRopeCacheV2, sku, port, view, format_name="ND", dtype="bf16",
            release=StackReleasePin.ASCEND_NIGHTLY.value, write_target=target, operand_port="output",
        ).value for port, view in (("k_cache", key_rope), ("ckv_cache", key)))
        owner = "cache_writer"
        ops.append(_realization(_op(owner, "add", (1,), deps=(pool.op_id,)), *writes))
        key_port, rope_port = "ckv_cache", "k_cache"
    reads = tuple(sparse_attention_affine_port(
        cann_symbols.SparseFlashAttentionVllm, sku, port, view, format_name="ND", dtype="bf16",
        release=StackReleasePin.ASCEND_NIGHTLY.value, operand_port=source_port,
    ).value for port, view, source_port in (
        ("key", key, key_port), ("value", key, key_port), ("key_rope", key_rope, rope_port),
    ))
    reader = replace(_op("sfa", "elementwise", (1,), deps=(owner,)), ports=OpPortContract(
        input_bindings=Slot.of(tuple(PortBindingRecord(NodeId(owner), PortName(port))
                                     for port in dict.fromkeys((key_port, rope_port), True))),
    ))
    prepared = _prepare((*ops, _realization(reader, *reads)))
    transfer_ids = tuple(prepared.affine.transfers)
    assert tuple(prepared.affine.transfers[op_id].kind for op_id in transfer_ids[-3:]) == (key_kind, key_kind, "Slice")
    assert tuple(value["producer"] for value in prepared.affine.inputs["sfa"]) == transfer_ids[-3:]
    assert tuple(op.op_id for op in prepared.affine.nodes)[-4:] == (*transfer_ids[-3:], "sfa")
    if sku == "A3":
        before_rope, before_key, after_rope, after_key = transfer_ids[:4]
        assert tuple(prepared.affine.transfers[op_id].kind for op_id in transfer_ids[:4]) == (
            "Slice", "Slice", "ViewCopy", "ViewCopy",
        )
        assert tuple(op.op_id for op in prepared.affine.nodes)[1:6] == (
            before_rope, before_key, owner, after_rope, after_key,
        )
        assert tuple(prepared.affine.inputs[op_id][0]["producer"] for op_id in transfer_ids[-3:]) == (
            after_key, after_key, after_rope,
        )
        for before, after in ((before_rope, after_rope), (before_key, after_key)):
            transfer = prepared.affine.transfers[after]
            assert transfer.source.alloc_id == prepared.affine.transfers[before].destination.alloc_id
            assert transfer.source_auth.value.producer_op_id == owner
            assert transfer.destination_version == 1
            assert owner in prepared.executable_edges[after][0]


def test_explicit_slice_epilog_requires_a_destination_view():
    source = _op("source", "view", (4, 5))
    target = _op("target", "view", (4, 5))
    owner = replace(_op("writer", "add", (4, 2), deps=("source", "target")), ports=OpPortContract(
        input_bindings=Slot.of((PortBindingRecord(NodeId("source"), PortName("output")),)),
        control_edges=Slot.of((ControlEdgeRecord(NodeId("target")),)),
    ))
    declaration = AffinePortRealization("output", _bit_view((4, 2), (80, 16), 16), intent="slice")
    direct = _prepare((source, target, _realization(owner, declaration)))
    dense_stage, = direct.affine.transfers.values()
    assert (dense_stage.kind, dense_stage.aclnn_symbol, dense_stage.destination.payload_bytes) == ("Slice", "aclnnSlice", 16)

    into_view = replace(declaration, destination=_bit_view((4, 2), (80, 16), 32),
                        write_target=Slot.of(AffinePortReference("target", "output")))
    prepared = _prepare((source, target, _realization(owner, into_view)))
    sliced, epilog = prepared.affine.transfers.values()
    assert (sliced.kind, epilog.kind) == ("Slice", "ViewCopy")
    assert epilog.source.alloc_id == sliced.destination.alloc_id
    assert (epilog.source_auth.value.start_bits, epilog.source_auth.value.end_bits) == (0, 128)
    assert epilog.destination.geometry == (32, (4, 2), (80, 16), 16)
    assert epilog.destination.alloc_id == "target.output"
    assert epilog.destination_version == 1


def test_read_only_broadcast_uses_zero_copy_when_consumer_accepts_strides():
    source = _op("source", "view", (4, 5))
    owner = _op("use", "elementwise", (3, 5), deps=("source",))
    declaration = AffinePortRealization("output", _bit_view((3, 5), (0, 16)), accepts_strided=True)
    prepared = _prepare((source, _realization(owner, declaration)))
    verdict = prepared.affine.verdicts["use", "output"]
    assert isinstance(verdict, AliasZeroCopyWitness)
    assert verdict.layout.strides_bits == (0, 16)
    assert not prepared.affine.transfers
    assert prepared.affine.inputs["use"][0]["layout"]["strides"] == (0, 1)
    with pytest.raises(ModelingError, match="unproved_affine_slice_or_permutation"):
        _prepare((source, _realization(owner, replace(declaration, accepts_strided=False))))


def test_pure_copy_cache_reuses_one_stage_across_different_control_predecessors():
    source = _op("source", "view", (4096, 4096))
    fence_a = _op("fence_a", "elementwise", (1,))
    declaration = AffinePortRealization("output", intent="dense_copy", shared_temporary="packed_source")
    first = _realization(replace(_op("first", "elementwise", (4096, 4096), deps=("source",)), ports=OpPortContract(
        control_edges=Slot.of((ControlEdgeRecord(NodeId("fence_a")),)),
    )), declaration)
    second = replace(first, op_id="second", ports=replace(
        first.ports, control_edges=Slot.of((ControlEdgeRecord(NodeId("fence_b")),)),
    ))
    fence_b = replace(fence_a, op_id="fence_b", data_deps=("first",))
    prepared = _prepare((source, fence_a, first, fence_b, second))
    (copy_id, transfer), = prepared.affine.transfers.items()
    assert transfer.destination.payload_bytes == 32 * 1024 * 1024
    assert prepared.edges[copy_id] == (("source",), ())
    assert prepared.executable_edges["first"] == ((copy_id,), ("fence_a",))
    assert prepared.executable_edges["second"] == ((copy_id,), ("fence_b",))


def test_typed_affine_absorption_rechecks_resolved_kernel_and_named_operand():
    source = _op("input", "view", (4, 5))
    symbol = "split_qkv_rmsnorm_rope_simt_kernel"
    op = _realization(_op("fused", "elementwise", (2, 3), deps=("input",)), AffinePortRealization(
        "output", _bit_view((2, 3), (80, 16), 16), fused_abi=symbol,
    ))
    prepared = _prepare((source, op))
    witness, = prepared.affine.absorbed["fused"]
    assert isinstance(witness, AbsorbedByFusedKernelWitness)
    assert witness.auth.value.producer_port_name == "output"
    assert witness.source.value.offset_bits == 16
    assert not prepared.affine.transfers
    operands = prepared.affine.inputs["fused"]
    abi = ResolvedAbiCapability(symbol, symbol, True, EMPTY_SLOT, "triton", "auto_default", EMPTY_SLOT)
    validate_affine_contraction_logical(op, abi, (witness,), operands)
    with pytest.raises(ModelingError, match="affine_fusion_abi_mismatch"):
        validate_affine_contraction_logical(op, replace(abi, aclnn_symbol="split_qkv_rmsnorm_rope_kernel"), (witness,), operands)
    with pytest.raises(ModelingError, match="affine_fusion_abi_mismatch"):
        validate_affine_contraction_logical(op, abi, (witness,), ({**operands[0], "state_version": 1},))
    for mutation in ({"offset": 1}, {"shape": (3, 5)}, {"strides": (6, 1)}):
        changed = {**operands[0], "layout": {**operands[0]["layout"], **mutation}}
        with pytest.raises(ModelingError, match="affine_fusion_abi_mismatch"):
            validate_affine_contraction_logical(op, abi, (witness,), (changed,))
    forged = replace(witness, source=Slot.of(replace(witness.source.value, offset_bits=32)))
    with pytest.raises(ModelingError, match="affine_fusion_abi_mismatch"):
        validate_affine_contraction_logical(op, abi, (forged,), operands)


def test_typed_affine_1_to_1_kernels_directional_service_and_strict_supply():
    case = compose_case("qwen3-8b", _A5, options={"admission_mode": _PROBE, "layers": 1, "tp": 1})
    spine, env, _, baseline = compile_origin_step(case, _STEP)
    invocation = spine.resolve_invocation(_STEP, environment=env)
    source = replace(_op("input", "view", (4, 64)), ports=OpPortContract(materialized=Slot.of(True)))
    sink = replace(
        _op("use", "cast", (3, 2), deps=("input",), dtype="fp32"),
        is_component_exit=True, ports=OpPortContract(component_exit=Slot.of(True)),
    )
    consumer = _realization(sink, AffinePortRealization(
        "output", _bit_view((3, 2), (16, 1024), 16),
    ))
    entry = (source, consumer)
    base_graph = invocation.logical_graph
    nodes = tuple(project_logical_nodes(entry, base_graph.phase, base_graph.checkpoint_quant.cache_state_abi))
    graph = replace(base_graph, nodes_by_rank=((0, nodes),), state_effects=(), published_outputs=())
    ledger = derive_source_obligation_ledger("affine-copy", StepBoundary("decode", 1, 128, 1, "model"), ())
    program = admit_logical_graph(graph, ledger, root_op_ids=("use",))
    rewritten = RewrittenStep(invocation.base, logical_nodes=((0, entry),), executable_nodes=((0, entry),))
    plan = compile_logical_program(
        program, case, baseline.hardware_env, env.stack_policy,
        env.abi_snapshot, DefaultAbiCapabilityResolver(),
        executable_nodes=rewritten.executable_nodes, rewritten=Slot.of(rewritten),
        resource_fusion=False, rewrite_names=(),
    )
    plan.validate_executable_abis()
    _, kernels = plan.kernels_by_rank[0]
    sliced, transposed, cast = kernels
    assert [kernel.abi_binding.device_kernel_expansion for kernel in kernels] == [("Slice",), ("Transpose",), ("Cast",)]
    assert transposed.data_deps == (sliced.occurrence_key[-1],)
    assert cast.data_deps == (transposed.occurrence_key[-1],)
    assert companion_parent_id(sliced) == "use"
    for kernel in (sliced, transposed):
        leaf = VectorPhysicsKernel().build_program(kernel, plan.hardware_env)
        arch = plan.hardware_env.microarch.value
        transfer = kernel.spec.affine_transfer.value
        reads = transfer.source.accessed_bytes(arch.hbm_burst_granule_bytes)
        assert leaf.total_work.hbm_read_bytes == reads
        written = leaf.total_work.hbm_write_bytes
        assert written == 12
        read_us = reads / (arch.hbm_read_gbps * 1000)
        write_us = written / (arch.hbm_write_gbps * 1000)
        assert leaf.lineage.theoretical_bound.hbm_floor_us == pytest.approx(
            max(read_us, write_us) + arch.hbm_rw_alpha * min(read_us, write_us)
        )
        assert leaf.total_work.aiv_ops == 0
    assert plan.verify_work_conservation().present
    broken = replace(sliced, inputs=(replace(sliced.inputs[0], affine_version=Slot.of(-1)),))
    with pytest.raises(ModelingError, match="post_lowering_work_conservation_violation:affine_transfer"):
        replace(plan, kernels_by_rank=((0, (broken, transposed, cast)),)).verify_work_conservation()
    proved = sliced.spec.affine_transfer.value
    assert proved.source_auth.value.end_bits == proved.source.alloc_bits == 4096
    for allocation_bits in (4096, 8192):
        invalid = replace(proved.source, offset_bits=4096, alloc_bits=allocation_bits)
        forged = replace(sliced, spec=affine_leaf_spec(replace(proved, source=invalid)),
                         inputs=(replace(sliced.inputs[0], affine_view=Slot.of(invalid)),))
        with pytest.raises(ModelingError, match="post_lowering_work_conservation_violation:affine_transfer"):
            replace(plan, kernels_by_rank=((0, (forged, transposed, cast)),)).verify_work_conservation()

    source_bits = BitAffineLayout("packed", 12, 8, 0, (3,), (4,), 4, DTypeCode.INT4)
    target_bits = BitAffineLayout("float", 96, 32, 0, (3,), (32,), 32, DTypeCode.FP32)
    conversion = AffineTransfer("Cast", source_bits, target_bits, cann_symbols.Cast)
    leaf = VectorPhysicsKernel().build_program(replace(cast, spec=affine_leaf_spec(conversion)), plan.hardware_env)
    assert (leaf.total_work.hbm_read_bytes, leaf.total_work.hbm_write_bytes, leaf.total_work.aiv_ops) == (2, 12, 3)


@pytest.fixture(scope="module")
def k31_copy_environment():
    case = compose_case("qwen3-8b", "Ascend910_9382", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1,
    })
    _, env, _, plan = compile_origin_step(case, _STEP)
    return env.abi_snapshot, plan.hardware_env


@pytest.mark.parametrize("transfer_kind", ["Slice", "ViewCopy", "tiny"])
def test_k31_affine_copy_uses_sealed_rw11_and_device_minimum(k31_copy_environment, transfer_kind):
    snapshot, hardware = k31_copy_environment
    shape = (2, 16896) if transfer_kind == "tiny" else (24828, 128, 1, 512)
    backing_width = 33792 if transfer_kind == "tiny" else 576
    packed = BitAffineLayout(
        "packed", prod(shape) * 16, 256, 0, shape, BitAffineIndexMap.dense_strides(shape, 16), 16, DTypeCode.BF16,
    )
    backing_shape = (*shape[:-1], backing_width)
    strided = BitAffineLayout(
        "backing", prod(backing_shape) * 16, 256, 0, shape,
        BitAffineIndexMap.dense_strides(backing_shape, 16), 16, DTypeCode.BF16,
    )
    transfer = (AffineTransfer("ViewCopy", packed, strided, cann_symbols.InplaceCopy) if transfer_kind == "ViewCopy"
                else AffineTransfer("Slice", strided, packed, cann_symbols.Slice))
    abi = bind_affine_transfer(transfer, snapshot, hardware.soc_arch)
    op = PhysicalKernelOp((0, 0, 0, "copy"), ("copy",), "vector", abi, (), (), affine_leaf_spec(transfer),
                          0, EMPTY_SLOT, 0, "eager", (), ())
    leaf = VectorPhysicsKernel().build_program(op, hardware)
    engine = _typed_engine(hardware, (op,))
    done = lower_leaf_program(leaf, hardware).start(engine, "copy", engine.submit("ready"))
    engine.advance()
    mixed = hardware.primitive_band("P01_datacopy", "hbm_rw11_bytes_per_s").value
    expected_us = 2 * packed.payload_bytes * 1e6 / mixed
    assert leaf.lineage.theoretical_bound.hbm_floor_us == pytest.approx(expected_us)
    assert leaf.stages[0].coupled
    if transfer_kind == "tiny":
        assert leaf.floor.setup_ms == 0
        assert 2.3 <= done.time * 1000 <= 4.0
    else:
        # The RW11 copy cap and the controller turnaround come from
        # independent observations. Both constrain a coupled transfer.
        overlay = hardware.rate_overlay.value
        read_us = packed.payload_bytes * 1e6 / overlay.hbm_read_rate.value
        write_us = packed.payload_bytes * 1e6 / overlay.hbm_write_rate.value
        turnaround = overlay.hbm_interleave_alpha.value * min(read_us, write_us)
        controller_us = max(read_us, write_us) + turnaround
        assert done.time * 1000 == pytest.approx(max(expected_us, controller_us), abs=0.01)


@pytest.mark.parametrize("granule", [1, 4, 32])
def test_affine_physical_byte_union_matches_enumeration(granule):
    for strides in product(range(-19, 20, 4), repeat=2):
        view = BitAffineLayout("packed", 512, 256, 128, (3, 4), strides, 4, DTypeCode.INT4)
        divisor = granule * 8
        occupied = {(view.bit_offset(index) + bit) // divisor
                    for index in product(range(3), range(4)) for bit in range(view.elem_bits)}
        assert view.accessed_bytes(granule) == len(occupied) * granule
    rows = BitAffineLayout("rows", 256_000_000, 256, 0, (1_000_000, 2), (256, 16), 16, DTypeCode.BF16)
    assert rows.accessed_bytes(4) == prod(rows.shape) * 2


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_affine_slice_transpose_and_view_write():
    torch, _ = require_live_npu()
    source = torch.arange(20, dtype=torch.float32, device="npu").reshape(4, 5)
    materialized = source[:, 1:4].transpose(0, 1).contiguous()
    target = torch.zeros((4, 5), dtype=source.dtype, device=source.device)
    view = target[:, 1:4]
    view.copy_(materialized.transpose(0, 1))
    assert materialized.stride() == (4, 1)
    assert view.stride() == (5, 1) and view.storage_offset() == 1
    assert target.cpu().tolist() == [[0, row * 5 + 1, row * 5 + 2, row * 5 + 3, 0] for row in range(4)]
    temporary = view.contiguous()
    temporary.add_(1)
    view.copy_(temporary)
    assert target.cpu().tolist() == [[0, row * 5 + 2, row * 5 + 3, row * 5 + 4, 0] for row in range(4)]
