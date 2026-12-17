# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub import abi_resolver
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering.abi_query import build_abi_query
from mindie_agent.sim.hub.lowering.kernel_spec import bind_triton_profile, build_kernel_spec
from mindie_agent.sim.hub.lowering.types import port as _declared_abi_port
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.hub_contracts import LayerQuantBinding, StackBindingPolicy
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CacheCommitKernelSpec,
    CollectiveKernelSpec,
    GroupedMatrixParams,
    MatrixKernelSpec,
    MlaParams,
    PagedAttentionParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_execution_contracts import OpAttentionContract
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.mla.leaf import PCP_SPARSE_PREFILL_LEAF
from mindie_agent.sim.prediction.operators.rotary.common import ROTARY_MUL_ABI, RotaryPhysics
from mindie_agent.sim.prediction.operators.triton import (
    ATTENTION_TRITON_KERNELS,
    MOE_ROUTING_TRITON_KERNELS,
    RECURRENT_TRITON_KERNELS,
    ROTARY_TRITON_KERNELS,
    VECTOR_TRITON_KERNELS,
    TritonKernel,
)
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from scripts.ci import check_sim_abi_leaf_closure as gate
from scripts.ci.check_sim_abi_leaf_closure import _tensor, triton_witness
from tests.sim.hub._fixtures import compose_hub_case as compose_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


def _op(implementation, spec, *, symbol="", launch="aclnn", inputs=(), outputs=(), group=EMPTY_SLOT):
    binding = ResolvedAbiCapability(implementation, symbol or implementation, True, Slot(), launch, "caller", Slot())
    return PhysicalKernelOp((0, 0, 0, implementation), (implementation,), "graph", binding, inputs, outputs,
                            spec, 0, group, 0, "eager", (), ())


def _program(op, hw):
    registry = DefaultLeafFamilyRegistry()
    bound = leaf_occurrence(op, registry)
    return registry.lookup(bound).kernel.build_program(bound, hw)


_TRITON_DOMAIN_OWNER: dict[TritonKernel, str] = {
    **{kernel: "vector" for kernel in VECTOR_TRITON_KERNELS},
    **{kernel: "rotary" for kernel in ROTARY_TRITON_KERNELS},
    **{kernel: "moe_routing" for kernel in MOE_ROUTING_TRITON_KERNELS},
    **{kernel: "attention" for kernel in ATTENTION_TRITON_KERNELS},
    **{kernel: "recurrent" for kernel in RECURRENT_TRITON_KERNELS},
}


@pytest.mark.parametrize("kernel", tuple(TritonKernel))
def test_triton_candidate_lowers_and_replays(kernel):
    assert not DefaultLeafFamilyRegistry().descriptor_for_family("triton").found
    op, attrs = triton_witness(kernel)
    bound = bind_triton_profile(op, attrs)
    assert isinstance(bound.spec, VectorNormKernelSpec)
    assert bound.spec.triton_program.present
    assert bound.spec.triton_program.value.grid_programs > 0
    assert bound.kernel_sha256 != op.kernel_sha256
    program = _program(bound, resolve_hardware_env("a5"))
    assert (program.family, program.implementation_id) == (_TRITON_DOMAIN_OWNER[kernel], kernel)
    assert program.tile_waves
    assert program.total_work.hbm_read_bytes > 0
    assert program.total_work.hbm_write_bytes > 0
    assert program.memory_delta.ub_peak_bytes > 0
    if kernel == TritonKernel.MAP_EXPERTS:
        assert bound.spec.triton_program.value.grid_programs == 3
        assert bound.spec.triton_program.value.tail_work.present
        assert bound.spec.triton_program.value.tail_work.value.vector_ops == 1
        assert program.total_work.total_aiv_ops == 17


def test_triton_leaf_derives_rope_and_rejects_invalid_geometry():
    op, attrs = triton_witness(TritonKernel.ROPE)
    hw = resolve_hardware_env("a5")
    assert _program(op, hw) == _program(bind_triton_profile(op, attrs), hw)
    with pytest.raises(ModelingError, match="triton_geometry_tensor_required:.*cos_sin_cache"):
        _program(replace(op, inputs=op.inputs[:-1]), hw)
    def source(width):
        return replace(attrs, execution=replace(attrs.execution, attention=OpAttentionContract(rotary_dim=Slot.of(width))))

    with pytest.raises(ModelingError, match="triton_invalid_rotary_geometry"):
        bind_triton_profile(op, source(63))
    changed = bind_triton_profile(op, source(32))
    assert changed.kernel_sha256 != bind_triton_profile(op, attrs).kernel_sha256


def test_triton_indexing_rejects_an_undeclared_or_invalid_block():
    op, source = triton_witness(TritonKernel.MAP_EXPERTS)
    for block_size in (EMPTY_SLOT, Slot.of(-1)):
        broken = replace(op, logical_attrs=replace(op.logical_attrs, block_size=block_size))
        with pytest.raises(ModelingError, match="triton_positive_geometry_required:.*block_size"):
            bind_triton_profile(broken, source)


def test_scatter_pa_cache_writes_one_plane_without_reading_the_resident_pool():
    values = _tensor("x", (3, 128), "fp8_e4m3fn")
    cache = _tensor("cache", (256, 16, 128), "fp8_e4m3fn")
    slots = _tensor("slot_mapping", (3,), "int32")
    ports = tuple(TensorPortContract(t.name, "ND", t.dtype, t.logical_shape, t.physical_shape,
                                     t.payload_bytes, t.physical_bytes) for t in (values, cache, slots))
    spec = CacheCommitKernelSpec(tokens=3, row_bytes=128, source_dtype=values.dtype, cache_dtype=cache.dtype)
    op = _op("ScatterPaCache", spec, inputs=(values, cache, slots), outputs=(cache,))
    program = _program(replace(op, input_ports=ports), resolve_hardware_env("a5"))
    load, store = program.stages
    assert program.family == "sparse_indexer"
    assert sum(access.logical_bytes for access in load.hbm_accesses) == values.physical_bytes + slots.physical_bytes
    assert tuple(access.operand_port.value.value for access in load.hbm_accesses) == ("x", "slot_mapping")
    assert store.hbm_accesses[0].logical_bytes == values.physical_bytes
    assert store.latency_ms > 0


@pytest.mark.parametrize("implementation", ("SparseFlashAttentionVllm", "aclnnSparseFlashAttentionVllm"))
def test_sparse_flash_attention_vllm_uses_selected_latent_rows(implementation):
    hw = resolve_hardware_env("a5")
    spec = AttentionKernelSpec(
        variant="dsa_sparse_mla", phase="decode", sequences=((1, 128),), query_tokens=1,
        num_q_heads=8, num_kv_heads=1, head_dim=576, v_head_dim=512,
        mla=Slot.of(MlaParams(512, v_head_dim=512)),
        paged=Slot.of(PagedAttentionParams(selection_lists=((0, 1152, 2304),))),
    )
    op = _op(implementation, spec, symbol="aclnnSparseFlashAttentionVllm")
    program = _program(op, hw)
    assert program.family == "paged_mla"
    assert program.useful_flops.value == (("bf16", 2 * 8 * 3 * (576 + 512)),)
    assert program.total_work.mte2_aiv_bytes > 0
    assert program.total_work.hbm_write_bytes > 0
    with pytest.raises(ValueError, match="requires_float_selection_geometry"):
        _program(replace(op, spec=replace(spec, paged=Slot.of(PagedAttentionParams()))), hw)


def test_nonzero_charges_mask_scan_and_only_writes_surviving_coordinates():
    spec = VectorNormKernelSpec(variant="pointwise_alu", rows=32, width=128)
    source = _tensor("self", (32, 128))
    indices = _tensor("out", (3, 2), "int64")
    op = _op(symbols.NonzeroV2, spec, inputs=(source,), outputs=(indices,))
    program = _program(op, resolve_hardware_env("a5"))
    assert program.family == "vector"
    assert program.total_work.total_aiv_ops == 4096 + 4095 + 6
    assert program.stages[-1].hbm_accesses[0].logical_bytes == 48


def test_search_sorted_work_scales_with_binary_search_depth():
    spec = VectorNormKernelSpec(variant="pointwise_alu", rows=1, width=4)
    queries = _tensor("self", (4,))
    indices = _tensor("out", (4,), "int32")
    hw = resolve_hardware_env("a5")
    def build(length):
        return _program(_op(symbols.SearchSorted, spec, inputs=(_tensor("sorted_sequence", (length,)), queries),
                            outputs=(indices,)), hw)
    assert build(7).total_work.total_aiv_ops == 4 * (3 * 3 + 1)
    assert build(15).total_work.total_aiv_ops == 4 * (3 * 4 + 1)


def test_softplus_and_fused_gdn_have_distinct_vector_routes():
    hw = resolve_hardware_env("a5")
    quant = LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "stack_default")
    policy = StackBindingPolicy("raw-eager", "decode", "colocated")
    resolver = abi_resolver.DefaultAbiCapabilityResolver()
    snapshot = abi_resolver.load_cann_abi_snapshot("A5")
    node = LogicalOpNode("softplus", "softplus", 0, "decode", (), (), (), (), "")
    abi = resolver.resolve_abi(logical_op=node, hw=hw, cann_abi_snapshot=snapshot, stack_policy=policy,
                               quant_binding=quant, requested_layout="ND")
    assert abi.implementation_id == "aclnnSoftplus"
    op = _op(abi.implementation_id, VectorNormKernelSpec(variant="pointwise_activation", rows=4, width=16))
    program = _program(replace(op, abi_binding=abi), hw)
    assert program.family == "vector"
    assert any(stage.stage_id == "sfu" and stage.work.total_aiv_ops == 128 for stage in program.stages)
    registry = DefaultLeafFamilyRegistry()
    gating_recipe = "ascend_gdn_decode_gating"
    call = abi_resolver._Call(replace(node, semantic_kind="gdn_gating"), "A5", quant,
                              "ND", policy, Slot(), frozenset())
    (gating,), _ = abi_resolver._candidates(call, Slot())
    assert gating.implementation == "fused_gdn_gating_kernel"
    assert gating.implementation in registry.descriptor_for_family("vector").value.owned_implementation_ids
    assert gating_recipe not in registry.owned_implementation_ids


def test_engram_resolves_and_replays_the_broadcast_abi():
    hw = resolve_hardware_env("a5")
    quant = LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "stack_default")
    node = LogicalOpNode("engram", "engram_broadcast", 0, "decode", (), (), (), (), "")
    tier = hw.fabric.value.resolve_tier_for_group(2, spans_packages=False, spans_nodes=False, spans_pods=False)
    group = HcclCommGroup("tp:0,1", (0, 1), "HCCS", fabric_tier=tier.tier, link_semantics=tier.semantics)
    shape = (8, 128)
    payload = _tensor("payload", shape)
    case = compose_case("qwen3-8b", "a5", admission_mode=_PROBE, layers=1, tp=2, prompt_tokens=32, output_tokens=4)
    request = StepRequest("decode", admission_mode=_PROBE, context=32, sequences=2, scope="model")
    spine = CanonicalOriginSpine(parse_case(case))
    graph = spine.build_logical_graph(request, spine.resolve_environment(request))
    snapshot = abi_resolver.load_cann_abi_snapshot("A5")
    engram_tensor = TensorSpec("payload", shape, DTypeCode.BF16, payload.payload_bytes)
    engram_node = replace(
        node,
        logical_inputs=(engram_tensor,),
        logical_outputs=(engram_tensor,),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), wire_bytes=Slot.of(float(payload.payload_bytes))),
    )
    port = _declared_abi_port("payload", "bf16", shape)
    query = build_abi_query(engram_node, hw, snapshot, graph, Slot.of(group), (port,), (port,),
                       {"engram": engram_node})
    assert query.value.graph_motif == "catalog_engram_tp_broadcast"
    abi = abi_resolver.DefaultAbiCapabilityResolver().resolve_abi(
        logical_op=engram_node, hw=hw, cann_abi_snapshot=snapshot,
        stack_policy=StackBindingPolicy("raw-eager", "decode", "colocated"),
        quant_binding=quant, requested_layout="ND", abi_query=query,
    )
    assert (abi.implementation_id, abi.aclnn_symbol, abi.launch_path) == ("engram_broadcast", "HcclBroadcast", "hccl")
    spec = build_kernel_spec(engram_node, graph, abi, (), comm_group=Slot.of(group))
    assert isinstance(spec, CollectiveKernelSpec) and spec.collective == "broadcast"
    op = _op("engram_broadcast", spec,
             symbol="HcclBroadcast", launch="hccl", inputs=(payload,), outputs=(payload,), group=Slot.of(group))
    program = _program(replace(op, abi_binding=abi), hw)
    assert program.family == "collectives"
    assert program.total_work.hccl_bytes == payload.payload_bytes
    assert program.floor.minimum_ms > 0


@pytest.mark.parametrize("phase", ("prefill", "decode"))
def test_default_rotary_compiles_to_calibrated_rotary_leaf(phase):
    case = compose_case(
        "deepseek-v3", "a3", admission_mode=_PROBE, layers=1, tp=1, prompt_tokens=32, output_tokens=4,
        exclude_optimizations=("mla_prolog_fusion",),
    )
    request = StepRequest(phase, admission_mode=_PROBE, tokens=16 if phase == "prefill" else 1,
                          context=0 if phase == "prefill" else 32, sequences=2, scope="model")
    spine = CanonicalOriginSpine(parse_case(case))
    env = spine.resolve_environment(request)
    invocation = spine.resolve_invocation(request, environment=env)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    rotary = [op for _, ops in plan.kernels_by_rank for op in ops if op.abi_binding.implementation_id == ROTARY_MUL_ABI]
    assert rotary
    registry = DefaultLeafFamilyRegistry()
    for op in rotary:
        assert op.spec.variant == "rotary_embedding"
        assert op.spec.rotary.value.coefficient_dtype == op.spec.input_dtype
        bound = leaf_occurrence(op, registry)
        assert isinstance(registry.lookup(bound).kernel, RotaryPhysics)
        program = spine.lower_kernel(op, env.hardware).source
        assert program.family == "rotary"
        assert program.memory_delta.ub_peak_bytes > 0
        assert program.total_work.total_aiv_ops >= 3 * op.spec.rows * op.spec.rotary.value.rotary_width
        assert any(stage.placement for stage in program.stages)


def test_clipped_swiglu_shares_the_multitile_ub_pipeline():
    hw = resolve_hardware_env("a5")
    spec = VectorNormKernelSpec(
        variant="swiglu", rows=512, width=8192, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
    )
    clipped = _program(_op(symbols.ClippedSwiglu, spec), hw)
    swiglu = _program(_op(symbols.SwiGlu, spec), hw)
    assert clipped.family == swiglu.family == "vector"
    assert clipped.tile_waves and swiglu.tile_waves
    assert clipped.tile_waves[0].slots_depth == swiglu.tile_waves[0].slots_depth == 2
    assert clipped.memory_delta.ub_peak_bytes == swiglu.memory_delta.ub_peak_bytes > 0
    assert clipped.total_work.total_aiv_ops > swiglu.total_work.total_aiv_ops


@pytest.mark.parametrize("implementation", ("DequantSwigluQuant", symbols.DequantSwigluQuant))
def test_dequant_swiglu_aliases_share_the_grouped_aiv_epilogue(implementation):
    spec = MatrixKernelSpec(variant="dequant_swiglu_quant", m=4, n=128, dtype_a=DTypeCode.INT32, output_dtype=DTypeCode.INT8,
                            grouped=Slot.of(GroupedMatrixParams(group_list_type="none")))
    program = _program(_op(implementation, spec, symbol=symbols.DequantSwigluQuant), resolve_hardware_env("a2"))
    assert program.family == "grouped_moe"
    assert program.total_work.hbm_read_bytes > 4 * 128 * 4
    assert program.total_work.total_aiv_ops > 0
    assert not program.total_work.aic_flops


@pytest.mark.parametrize("symbol", (symbols.GroupedMatmulSwigluQuant, symbols.GroupedMatmulSwigluQuantV2))
def test_grouped_swiglu_abis_use_both_cube_and_aiv(symbol):
    spec = MatrixKernelSpec(variant="grouped_swiglu_quant", m=8, n=128, k=128, dtype_a=DTypeCode.INT8,
                            dtype_b=DTypeCode.INT8, compute_dtype=DTypeCode.INT8, output_dtype=DTypeCode.INT8,
                            grouped=Slot.of(GroupedMatrixParams(group_list_type="none")))
    program = _program(_op(symbol, spec), resolve_hardware_env("a2"))
    assert program.family == "grouped_moe"
    assert program.total_work.aic_flops
    assert program.total_work.total_aiv_ops > 0


def test_closure_gate_checks_runtime_candidates_and_inline_literals(capsys):
    registry = DefaultLeafFamilyRegistry()
    assert registry.descriptor_for_family(PCP_SPARSE_PREFILL_LEAF.family_name).value is PCP_SPARSE_PREFILL_LEAF
    assert gate.main() == 0
    # DCP adds the one-token peer pack and the fused merge to the 18 original programs.
    assert {TritonKernel.PACK_T1_PEER, TritonKernel.FUSED_MERGE} <= ATTENTION_TRITON_KERNELS
    assert "20 Triton programs" in capsys.readouterr().out
    assert gate._ast_ids('''
def _candidates():
    return (_Abi("inline", "other_symbol"), "return_literal"), "reason"

def alias():
    return replace(base, implementation="new_id")
''', {}) == {"inline", "return_literal", "new_id"}
    incomplete = DefaultLeafFamilyRegistry(tuple(d for d in registry.descriptors() if d is not PCP_SPARSE_PREFILL_LEAF))
    missing_id, = PCP_SPARSE_PREFILL_LEAF.owned_implementation_ids
    assert f"unowned resolver implementation IDs: {missing_id}" in gate.check_closure(incomplete)
    with pytest.raises(ValueError, match="duplicate_leaf_implementation"):
        DefaultLeafFamilyRegistry((*registry.descriptors(), replace(PCP_SPARSE_PREFILL_LEAF, family_name="duplicate")))
