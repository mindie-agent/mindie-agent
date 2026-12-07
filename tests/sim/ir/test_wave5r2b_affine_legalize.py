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

from dataclasses import replace
from itertools import product

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
from mindie_agent.sim.hub.lowering import (
    ROPE_PRECOMPUTE_SYMBOL,
    _compile_rank,
    _kernel_companions,
    _rank_inputs,
    _uses_1d_text_rope,
    companion_parent_id,
)
from mindie_agent.sim.ir.affine_legalize import (
    AbsorbedByFusedKernelWitness,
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
from mindie_agent.sim.ir.conservation import BitAffineIndexMap
from mindie_agent.sim.ir.domain_types import PortName, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpPortContract, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_domain_contracts import (
    FusionBoundaryDeclaration,
    LogicalOpAttributes,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpFusionContract
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.execution.submission import is_zero_kernel_view
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import RankOps, StepRequest

_LAYOUT = BitAffineLayout("allocation", 16384, 256, 0, (1, 128), (4096, 16), 16, "bf16")
_AUTH = AuthorizedBitRegion("producer", "payload", 3, 0, 16384)
_CONSUMER = ConsumerPortContract("consumer", "x", "BF16", 16)
_A5 = "Ascend950DT_9582"
_STEP = StepRequest("decode", tokens=1, context=128, scope="model")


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
        "Slice", "bf16", "BF16", "non_dense_strided_view",
    )
    assert isinstance(legalize_affine_edge(strided, _AUTH, replace(_CONSUMER, accepts_strided=True)),
                      AliasZeroCopyWitness)
    cast = replace(_CONSUMER, required_dtype="fp32")
    assert legalize_affine_edge(strided, _AUTH, cast) == MaterializeGlueOpWitness(
        "Cast", "bf16", "fp32", "dtype_conversion",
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
    nibble = replace(_LAYOUT, shape=(2,), strides_bits=(4,), offset_bits=4, elem_bits=4, dtype="int4")
    byte_abi = replace(_CONSUMER, required_dtype="int4", required_align_bits=8)
    assert isinstance(legalize_affine_edge(nibble, _AUTH, replace(byte_abi, required_align_bits=4)),
                      AliasZeroCopyWitness)
    assert legalize_affine_edge(nibble, _AUTH, byte_abi) == MaterializeGlueOpWitness(
        "ContiguousTensorMove", "int4", "int4", "unaligned_bit_offset",
    )


def _op(op_id, family, shape, *, deps=(), dtype="bf16", layout="ND", source_layout=EMPTY_SLOT):
    return OpSpec(
        op_id, family, "decode", 0, -1, (), shape, shape, shape, shape,
        deps=deps, dtype=dtype, layout=layout, ports=OpPortContract(source_layout=source_layout),
    )


def test_affine_view_cannot_exceed_declared_storage_bytes():
    layout = TensorLayoutDeclaration(Slot.of((1, 2)), (4, 1), Slot.of((1, 4)))
    source = _op("source", "elementwise", (1, 2)).with_ports(OpPortContract(
        materialized=Slot.of(True),
        tensor_outputs=(TensorGeometry(PortName("output"), layout=Slot.of(layout), storage_bytes=Slot.of(4)),),
    ))
    view = _op("slice", "slice_view", (1, 1), deps=("source",), source_layout=Slot.of(
        replace(layout, shape=Slot.of((1, 1)), offset=2),
    ))
    with pytest.raises(ModelingError, match="affine_legalization:slice:out_of_authorized_bit_region"):
        _rank_inputs(RankOps(0, (source, view)))


def test_cast_from_unmaterialized_zero_byte_alias_view_is_legalized():
    layout = TensorLayoutDeclaration(Slot.of((1, 2)), (2, 1), Slot.of((1, 2)))
    source = _op("source", "elementwise", (1, 2)).with_ports(OpPortContract(
        materialized=Slot.of(True),
        tensor_outputs=(TensorGeometry(PortName("output"), layout=Slot.of(layout), storage_bytes=Slot.of(4)),),
    ))
    view = _op("view", "tensor_view", (1, 2), deps=("source",), source_layout=Slot.of(layout)).with_ports(OpPortContract(
        materialized=Slot.of(False),
        source_layout=Slot.of(layout),
        tensor_outputs=(TensorGeometry(PortName("output"), layout=Slot.of(layout), storage_bytes=Slot.of(0)),),
    ))
    cast_op = _op("cast", "cast", (1, 2), deps=("view",), dtype="fp32")
    prepared = _rank_inputs(RankOps(0, (source, view, cast_op)))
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
    assert is_zero_kernel_view(replace(view, family="tensor_view")) is dense
    assert not is_zero_kernel_view(view.with_ports(OpPortContract()))
    assert not is_zero_kernel_view(replace(view, dtype="int4", ports=OpPortContract(
        source_layout=Slot.of(replace(source_layout, offset=1)),
    )))
    assert not is_zero_kernel_view(view.with_ports(replace(view.ports, materialized=Slot.of(True))))
    assert not is_zero_kernel_view(replace(view, quant=replace(view.quant, output_format=Slot.of("fp32"))))
    overrun = replace(view, ports=replace(view.ports, source_layout=Slot.of(replace(source_layout, offset=10000))))
    with pytest.raises(ModelingError, match="out_of_authorized_bit_region"):
        _rank_inputs(RankOps(0, (source, overrun, cast)))
    entry = RankOps(0, (source, view, cast))
    prepared = _rank_inputs(entry)
    assert ("slice" in prepared.executable_edges) is not dense
    assert prepared.affine_glue["cast"].kind == "Cast"

    case = compose_case("qwen3-8b", _A5, options={"layers": 1, "tp": 1})
    _, env, graph, plan = compile_origin_step(case, _STEP)
    kernels = tuple(_compile_rank(
        entry, (), plan.hardware_env, env.stack_policy, env.abi_snapshot, DefaultAbiCapabilityResolver(),
        graph, Topology(case.machine, case.runtime.parallel), plan.feature_plan,
        case, (), prepared=prepared, prepared_replica=0,
    ))
    assert tuple(kernel.abi_binding.aclnn_symbol for kernel in kernels) == (
        (cann_symbols.Cast,) if dense else ("aclnnSlice", cann_symbols.Cast)
    )
    if not dense:
        assert kernels[0].abi_binding.device_kernel_expansion == ("Slice",)
        assert kernels[1].input_ports[0].producer_op_id == "slice"
        assert kernels[0].declared_work.hbm_read_bytes == kernels[0].declared_work.hbm_write_bytes > 0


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
    fused = _op("fused", "elementwise", shape, deps=("source",)).with_execution(OpExecutionContract(
        fusion=OpFusionContract(fusion_boundary=Slot.of(boundary)),
    ))
    absorbed = _rank_inputs(RankOps(0, (source, glue, fused)))
    assert absorbed.absorbed_conversions == {"fused": (AbsorbedByFusedKernelWitness("fused", conversion),)}
    assert "conversion" not in absorbed.executable_edges

    consumer = _op("other", "elementwise", shape, deps=("conversion",))
    shared = _rank_inputs(RankOps(0, (source, glue, fused, consumer)))
    assert shared.affine_glue["conversion"].kind == conversion
    assert "conversion" in shared.executable_edges


def test_no_aicpu_companion_for_expanded_a3_collective():
    case = compose_case("qwen3-8b", "a3", options={"tp": 2, "layers": 1})
    _, _, _, plan = compile_origin_step(case, _STEP)
    kernels = tuple(op for _, rank in plan.kernels_by_rank for op in rank)
    assert plan.hardware_env.soc_arch == "A3"
    allreduce = next(op for op in kernels if op.family == "allreduce")
    collective = replace(allreduce, abi_binding=replace(allreduce.abi_binding, hccl_expansion_mode=Slot.of("AI_CPU")))
    assert tuple(_kernel_companions(collective, plan.hardware_env, uses_1d_text_rope=True)) == (collective,)
    assert all("aicpukernel" not in op.abi_binding.aclnn_symbol.casefold() for op in kernels)
    assert companion_parent_id(collective) == collective.occurrence_key[-1]


@pytest.mark.parametrize(("model", "count"), [
    ("qwen3-8b", 4), ("qwen3-32b", 4), ("qwen3-30b-a3b", 4),
    ("qwen3.5-27b", 0), ("qwen3.6-27b", 0), ("qwen3.8-27b", 0), ("gemma-4-26b-a4b", 0),
])
def test_rope_companion_in_catalog_plans(model, count):
    case = compose_case(model, _A5, options={"tp": 1, "layers": 4})
    _, _, _, plan = compile_origin_step(case, _STEP)
    plan.validate_executable_abis()
    kernels = {op.occurrence_key[-1]: op for _, rank in plan.kernels_by_rank for op in rank}
    companions = tuple(op for op in kernels.values() if op.abi_binding.aclnn_symbol == ROPE_PRECOMPUTE_SYMBOL)
    assert len(companions) == count
    if model in {"qwen3.5-27b", "qwen3.6-27b"}:
        assert any(op.abi_binding.aclnn_symbol == cann_symbols.AddRmsNorm for op in kernels.values())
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
    case = compose_case("qwen3-8b", chip, options={"tp": 1, "layers": 1})
    _, env, graph, plan = compile_origin_step(case, _STEP)
    resolver = DefaultAbiCapabilityResolver()
    for family in ("rmsnorm", "add_rmsnorm"):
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
