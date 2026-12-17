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
from mindie_agent.contracts.abi_registry import resolve_captured_signature
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.backends.abi_registry import (
    register_abi_snapshot,
    replace_abi_snapshot,
    unregister_abi_snapshot,
)
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import (
    DCCI_AFTER_KERNEL_END,
    SUPERKERNEL_FAMILY,
    DefaultAbiCapabilityResolver,
    _deferred_primitive,
    load_cann_abi_snapshot,
    resolve_abi_registry,
)
from mindie_agent.sim.hub.evaluator import (
    evaluate_physical_plan,
    leaf_occurrence,
    lower_physical_kernel,
)
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering import SuperKernelTransaction, seal_superkernel_region
from mindie_agent.sim.hub.lowering.types import abi_dtype
from mindie_agent.sim.hub.lowering.types import port as _declared_abi_port
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import InvocationFloorEntry, ValidatedDomainId
from mindie_agent.sim.ir.domain_types import ResourceKey
from mindie_agent.sim.ir.hub_contracts import StackBindingPolicy
from mindie_agent.sim.ir.leaf_program import DeliveryTerm, LeafStageSpec, ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import ElimWitness, SuperKernelRegionSpec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.rotary.common import ROTARY_MUL_ABI, RotaryPhysics
from mindie_agent.sim.prediction.results import resolve_operator_kernel_binding
from mindie_agent.sim.reconciliation.projection import project_expected_kernel
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot, AbiQueryKey, AbiShapeConstraints
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    SimulationSpec,
)
from tests.sim.hub._fixtures import compile_hub_step as compile_origin_step
from tests.sim.hub._fixtures import compose_hub_case as compose_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_STEP = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=128, sequences=1, scope="model")
_RECIPE = {"layers": 1, "quant": "bf16"}
_DCCI_FLOOR_MS = 0.025
_FOURTH_ARCH = "A6-W10"
_FOURTH_SKU = "W10-Topology"


@pytest.fixture(scope="module")
def a5_step():
    return compile_origin_step(compose_case("qwen3-32b", "a5", options={"admission_mode": _PROBE, **_RECIPE}), _STEP)


def _query(op, hw, symbol):
    def ports(items):
        return tuple(_declared_abi_port(p.port_name, abi_dtype(p.dtype), p.logical_shape, p.storage_format)
                     for p in items)

    return AbiQueryKey.create(
        soc_arch=hw.soc_arch, sku_id=hw.canonical_sku, abi_id=symbol, graph_motif=op.family,
        model_scope="target", draft_quant_mode="none", pr_track="shipping",
        operands=ports(op.input_ports), outputs=ports(op.output_ports), rank_placement="local",
        world_size=1, comm_group_id="none", comm_domain_width=1, comm_dtype="none",
        reduction_kind="none", activation_kind="none", activation_params=(), has_bias=False,
        has_active_mask=False, dispatch_quant_mode=-1, shared_experts_per_rank=0, top_k=0,
        moe_expert_num=0, qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False,
        pcp_size=1, kv_cache_dtype="none", has_kpool_indexer=False, dcp_size=1, is_act_and_mul=False,
        enabled_stack_passes=frozenset(), stack_or_cann_version="9.3",
    )


@pytest.fixture(params=(
    ("gqa", "MIX_AIC", "superkernel_mix_aic", "sk_262_TestMixedBody"),
    ("swiglu", "AI_VECTOR_CORE", "superkernel_aiv", "sk_263_TestVectorBody"),
))
def region_inputs(a5_step, request):
    family, core, motif, symbol = request.param
    _, _, _, plan = a5_step
    ordinary = next(op for _, ops in plan.kernels_by_rank for op in ops if op.family == family)
    hw = plan.hardware_env
    arch = hw.microarch.value
    hw = replace(hw, microarch=Slot.of(replace(
        arch, invocation_floor_entries=(*arch.invocation_floor_entries,
                                        InvocationFloorEntry(ResourceKey(DCCI_AFTER_KERNEL_END), _DCCI_FLOOR_MS)),
    )))
    region = SuperKernelRegionSpec(
        "sk-region", ((0, ordinary.occurrence_key[-1]),), "test-compiler", symbol,
        dcci_after_kernel_end=Slot.of((".*",)), compiler_receipt_sha256=Slot.of("a" * 64),
    )
    query = _query(ordinary, hw, symbol)
    old = resolve_abi_registry().get_snapshot("A5")
    snapshot = load_cann_abi_snapshot("A5")
    source = next(row for row in old.entries if row.abi_id == ordinary.abi_binding.abi_id)
    row = replace(
        source, entry_id=f"{symbol}-joint-probe", abi_id=symbol, symbol_or_kernel=symbol,
        backend_kind="cann_aclnn", role=SUPERKERNEL_FAMILY, graph_motif=motif,
        device_kernel_expansion=(symbol,), dtype_tuple=(tuple(port.dtype for port in query.operands),),
        allowed_output_tuples=(tuple(port.dtype for port in query.outputs),),
        shape_constraints=AbiShapeConstraints(), allowed_activations=frozenset({"none"}),
        verified_cann_versions=(snapshot.cann_version,),
    )
    replace_abi_snapshot(AbiCatalogSnapshot.create(
        "A5", old.sku_id, old.stack_or_cann_version, (*old.entries, row), schema_version=old.schema_version,
    ))
    try:
        yield ordinary, hw, region, core, query, snapshot
    finally:
        replace_abi_snapshot(old)


def test_verified_superkernel_runs_a_single_occurrence_with_terminal_dcci(region_inputs, a5_step):
    ordinary, hw, region, core, query, _ = region_inputs
    _, _, _, plan = a5_step
    resolver = DefaultAbiCapabilityResolver()
    snapshot = load_cann_abi_snapshot("A5")
    registry = DefaultLeafFamilyRegistry()
    phase = lower_physical_kernel(ordinary, hw, registry).source
    receipts = []
    for selectors in ((".*",), ()):
        declaration = replace(region, dcci_after_kernel_end=Slot.of(selectors))
        abi = resolver.resolve_superkernel(region=declaration, core_type=core, hw=hw, snapshot=snapshot, query=query)
        op = replace(ordinary, family=SUPERKERNEL_FAMILY, abi_binding=abi, region_members=(ordinary,))
        region_program = seal_superkernel_region(
            op, hw, (phase,), dcci_writeback_bytes=Slot.of(64) if selectors else EMPTY_SLOT,
        )
        assert abi.dcci_enabled is bool(selectors)
        assert len(region_program.phases) == 1 + bool(selectors)
        if selectors:
            stage = region_program.phases[-1].stages[0]
            assert stage.stage_id == DCCI_AFTER_KERNEL_END
            assert stage.latency_ms == _DCCI_FLOOR_MS
            assert stage.work.hbm_write_bytes == stage.work.l2_bytes == 64
        updated_plan = replace(
            plan, hardware_env=hw,
            kernels_by_rank=tuple((rank, tuple(op if k is ordinary else k for k in kernels))
                                  for rank, kernels in plan.kernels_by_rank),
            sealed_region_programs=((op.occurrence_key, region_program),),
        )
        receipt = evaluate_physical_plan(updated_plan)
        assert len(receipt.kernels) == sum(len(kernels) for _, kernels in plan.kernels_by_rank)
        row = next(row for row in receipt.kernels if row.occurrence_key == op.occurrence_key)
        assert row.aclnn_symbol == declaration.abi_symbol
        assert row.core_type == ("MIX" if core == "MIX_AIC" else "AIV")
        assert row.abi_invocation.value.status == "complete"
        projected = project_expected_kernel(row, op)
        assert projected.superkernel_admission.abi_symbol == region.abi_symbol
        assert projected.superkernel_admission.compiler_receipt_sha256 == "a" * 64
        assert projected.superkernel_admission.dcci_after_kernel_end == selectors
        receipts.append(row)
    with_dcci, without_dcci = receipts
    assert with_dcci.duration_ns - without_dcci.duration_ns >= _DCCI_FLOOR_MS * 1e6
    assert with_dcci.hbm_write_bytes - without_dcci.hbm_write_bytes == 64


def test_superkernel_requires_abi_and_hardware_evidence(region_inputs, a5_step):
    ordinary, hw, region, core, query, old_snapshot = region_inputs
    _, env, graph, _ = a5_step
    resolver = DefaultAbiCapabilityResolver()
    snapshot = load_cann_abi_snapshot("A5")

    def resolve(*, declaration=region, hardware=hw, catalog=snapshot, core_type=core):
        return resolver.resolve_superkernel(region=declaration, core_type=core_type, hw=hardware,
                                           snapshot=catalog, query=query)

    with pytest.raises(UnmodeledCapabilityError, match="superkernel_compiler_dcci_evidence_required"):
        resolve(declaration=replace(region, compiler_receipt_sha256=EMPTY_SLOT))
    with pytest.raises(UnmodeledCapabilityError, match="superkernel_compiler_dcci_evidence_required"):
        resolve(declaration=replace(region, dcci_after_kernel_end=EMPTY_SLOT))
    with pytest.raises(UnmodeledCapabilityError, match="superkernel_l2_hardware_evidence_required"):
        resolve(hardware=replace(hw, microarch=EMPTY_SLOT))
    with pytest.raises(UnmodeledCapabilityError, match="superkernel_dcci_hardware_timing_required"):
        resolve(hardware=env.hardware)
    with pytest.raises(UnmodeledCapabilityError, match="superkernel_abi_snapshot_evidence_required"):
        resolve(catalog=old_snapshot)
    with pytest.raises(UnmodeledCapabilityError, match="superkernel_verified_abi_required"):
        resolve(core_type="AI_VECTOR_CORE" if core == "MIX_AIC" else "MIX_AIC")

    registry = DefaultLeafFamilyRegistry()
    abi = resolve()
    op = replace(ordinary, family=SUPERKERNEL_FAMILY, abi_binding=abi)
    with pytest.raises(UnmodeledCapabilityError, match="superkernel_sealed_phases_required"):
        lower_physical_kernel(op, hw, registry)
    phase = lower_physical_kernel(ordinary, hw, registry).source
    with pytest.raises(UnmodeledCapabilityError, match="superkernel_dcci_writeback_evidence_required"):
        seal_superkernel_region(op, hw, (phase,))
    with pytest.raises(UnmodeledCapabilityError, match="SIM_CAPABILITY_GAP_V021|superkernel_region_evidence_required"):
        registry.lookup(replace(ordinary, abi_binding=replace(ordinary.abi_binding, aclnn_symbol=region.abi_symbol)))

    assert not _deferred_primitive(DCCI_AFTER_KERNEL_END)
    node = next(node for _, nodes in graph.nodes_by_rank for node in nodes)
    quant = graph.checkpoint_quant.layer_bindings[0]
    policy = StackBindingPolicy("raw-eager", "decode", "colocated")
    with pytest.raises(UnmodeledCapabilityError, match="superkernel_region_evidence_required"):
        resolver.resolve_abi(
            logical_op=replace(node, semantic_kind=DCCI_AFTER_KERNEL_END), hw=hw, cann_abi_snapshot=snapshot,
            stack_policy=policy, quant_binding=quant, requested_layout="ND",
        )


def test_rotary_phase_keeps_its_native_body_with_a_superkernel_capture_label():
    case = compose_case("deepseek-v3", "a3", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "prompt_tokens": 32, "output_tokens": 4,
        "exclude_optimizations": ("mla_prolog_fusion",),
    })
    _, env, _, plan = compile_origin_step(case, _STEP)
    registry = DefaultLeafFamilyRegistry()
    op = next(op for _, ops in plan.kernels_by_rank for op in ops
              if op.abi_binding.implementation_id == ROTARY_MUL_ABI)
    bound = leaf_occurrence(op, registry)
    physics = registry.lookup(bound).kernel
    assert isinstance(physics, RotaryPhysics)
    original = physics.build_program(bound, env.hardware)
    tagged = replace(bound, abi_binding=replace(
        bound.abi_binding, device_kernel_expansion=("sk_263_TestVectorBody", DCCI_AFTER_KERNEL_END),
    ))
    assert physics.build_program(tagged, env.hardware) == original
    with pytest.raises(UnmodeledCapabilityError, match="load3d"):
        physics.build_program(replace(bound, abi_binding=replace(
            bound.abi_binding, device_kernel_expansion=("load3d",),
        )), env.hardware)


def test_superkernel_elimination_checks_transaction_lifetime_and_actual_l2_service(region_inputs):
    ordinary, hw, region, core, query, _ = region_inputs
    registry = DefaultLeafFamilyRegistry()
    resolver = DefaultAbiCapabilityResolver()
    anchor = ordinary.occurrence_key
    consumer = (*anchor[:3], "consume")
    members = (region.members[0], (anchor[0], consumer[-1]))
    domain = ValidatedDomainId(f"die:{anchor[2]}:l2")
    witness = ElimWitness("tx41", "l2:intermediate", 0, 1, 64, 64, version=7,
                          producer=Slot.of(members[0]), consumers=(members[1],), coherence_domain=Slot.of(domain))
    transaction = SuperKernelTransaction("tx41", "write", 64, members[0], (members[1],), 7, domain)
    phase = lower_physical_kernel(ordinary, hw, registry).source
    producer_work = ResourceWorkTerms(aic_flops=phase.total_work.aic_flops, l2_bytes=64)
    consumer_work = ResourceWorkTerms(aiv_ops=64, l2_bytes=64)
    l2_delivery = (DeliveryTerm(witness.replacement_residence_id, 64),)
    producer = replace(
        phase, execution_kind="dag", stages=(LeafStageSpec("produce", work=producer_work, deliveries=l2_delivery),),
        branches=(), tile_waves=(), sync_edges=(), use_c11_wave_accel=False, total_work=producer_work,
    )
    second = replace(producer, occurrence_key=consumer, total_work=consumer_work,
                     stages=(LeafStageSpec("consume", work=consumer_work, deliveries=l2_delivery),))
    old_work = replace(producer_work, hbm_write_bytes=64, l2_bytes=0)
    old = replace(producer, total_work=old_work, stages=(
        LeafStageSpec("write", work=old_work, deliveries=(DeliveryTerm("tx41", 64),)),
    ))

    def seal(witnesses, lowered=(producer, second)):
        declaration = replace(region, members=members, eliminations=witnesses, dcci_after_kernel_end=Slot.of(()))
        abi = resolver.resolve_superkernel(
            region=declaration, core_type=core, hw=hw, snapshot=load_cann_abi_snapshot("A5"), query=query,
        )
        op = replace(ordinary, abi_binding=abi, family=SUPERKERNEL_FAMILY,
                     source_logical_ids=tuple(member[1] for member in members))
        return seal_superkernel_region(op, hw, lowered, unfused=(old, second), transactions=(transaction,))

    assert seal((witness,)).memory_delta.l2_working_set_bytes >= 64
    with pytest.raises(ModelingError, match="superkernel_elimination_inventory_mismatch"):
        seal(())
    with pytest.raises(ModelingError, match="superkernel_elimination_identity_mismatch"):
        seal((replace(witness, version=8),))
    with pytest.raises(ModelingError, match="superkernel_elimination_residence_mismatch"):
        seal((replace(witness, life_hi=0),))
    with pytest.raises(ModelingError, match="superkernel_replacement_l2_service_required"):
        seal((witness,), (producer, replace(second, stages=(LeafStageSpec("missing_l2"),))))
    with pytest.raises(ModelingError, match="superkernel_replacement_delivery_mismatch"):
        seal((replace(witness, replacement_residence_id="l2:wrong"),))


def test_fourth_arch_grounds_symbols_and_compiles_through_public_entry_point():
    def _compile_base_a2(model_name: str):
        spec = SimulationSpec(
            model=model_name,
            hardware=HardwareTarget(sku="Ascend910B4", num_devices=1),
            opt=OptimizationSpec(quant="bf16"),
            expert=ExpertOverrides(layers=1),
            admission_tier="structural_probe",
        )
        return compile_logical_step(resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=1, ctx=128)))

    def _compile_on_machine(compiled_base, target_machine):
        built = compiled_base.build_result
        case_4th = replace(built.deployment.as_case(), machine=target_machine)
        spine_4th = CanonicalOriginSpine(
            case_4th, leaf_registry=Slot.of(DefaultLeafFamilyRegistry()), resource_fusion=False,
        )
        env_4th = spine_4th.resolve_environment(_STEP, scenario=replace(built.deployment.contract, hardware=target_machine))
        plan_4th = spine_4th.compile_logical_program(
            compiled_base.verified_program,
            environment=env_4th,
            request=_STEP,
            request_views=dict(built.request.requests_by_replica),
            resource_fusion=False,
        )
        return spine_4th, env_4th, compiled_base.verified_program.graph, plan_4th

    compiled_a2 = _compile_base_a2("qwen3-32b")
    case = compiled_a2.build_result.deployment.as_case()
    a2 = compiled_a2.environment
    base = resolve_abi_registry().get_snapshot("A2")
    a3_embedding = next(row for row in resolve_abi_registry().get_snapshot("A3").entries if row.abi_id == "aclnnEmbedding")
    entries = tuple(replace(row, device_arch=_FOURTH_ARCH) for row in (*base.entries, a3_embedding))
    catalog = AbiCatalogSnapshot.create(
        _FOURTH_ARCH, _FOURTH_SKU, base.stack_or_cann_version, entries, schema_version=base.schema_version,
    )
    vector_rates = {f"vector_{dtype}": rate * 1e12 for dtype, rate in a2.hardware.vector_peaks_tflops
                    if dtype != "vector"}
    dies = tuple(replace(die, arch_family=_FOURTH_ARCH, sku=_FOURTH_SKU,
                         rates=tuple(sorted((dict(die.rates) | vector_rates).items())))
                 for die in case.machine.dies)
    machine = replace(case.machine, arch_family=_FOURTH_ARCH, sku=_FOURTH_SKU, dies=dies)
    compiled_routed = _compile_base_a2("qwen3-30b-a3b")
    register_abi_snapshot(catalog)
    try:
        _, env, _, plan = _compile_on_machine(compiled_a2, machine)
        assert env.hardware.soc_arch == _FOURTH_ARCH
        assert env.hardware.canonical_sku == _FOURTH_SKU
        assert env.abi_snapshot.manifest_sha256 == catalog.payload_sha256
        embedding = next(kernel for _, kernels in plan.kernels_by_rank for kernel in kernels
                         if kernel.family == "embedding")
        grounded = resolve_operator_kernel_binding(
            None, family=embedding.family, implementation=embedding.abi_binding.implementation_id,
            arch_family=_FOURTH_ARCH.lower(), abi=embedding.abi_binding, require_executable=True,
        )
        assert grounded is not None and grounded.kernel_id == embedding.abi_binding.device_kernel_expansion[0]
        assert embedding.abi_binding.upstream_source_ref
        receipt = evaluate_physical_plan(plan)
        assert receipt.summary.step_span_ns > 0
        assert any(row.occurrence_key[-1].endswith(".gate_up") and row.family == "gemm" and row.aclnn_symbol
                   for row in receipt.kernels)
        _, _, _, routed_plan = _compile_on_machine(compiled_routed, machine)
        routed_receipt = evaluate_physical_plan(routed_plan)
        assert any(row.family == "grouped_gemm" and row.aclnn_symbol == "aclnnGroupedMatmulV4"
                   for row in routed_receipt.kernels)
    finally:
        unregister_abi_snapshot(_FOURTH_ARCH)
    assert resolve_operator_kernel_binding(
        None, family="embedding", implementation="", arch_family=_FOURTH_ARCH,
    ) is None
    assert evaluate_physical_plan(replace(plan)).receipt_sha256 == receipt.receipt_sha256


def test_compiled_capture_name_and_sparse_custom_symbol_resolve_their_abi_templates():
    for name in ("sk_262_MatMulV3_AddRmsNormBias", "sk_263_full_model_start_static_kernel_ScatterPaKvCache"):
        assert resolve_captured_signature(DEFAULT_ABI_REGISTRY, name=name, op_type=None).abi_id == "SuperKernel"
    sparse = resolve_captured_signature(DEFAULT_ABI_REGISTRY, name="sparse_flash_attention_vllm", op_type=None)
    assert sparse.abi_id == "aclnnSparseFlashAttentionVllm"
    assert sparse.inputs[3].name == "sparse_indices"
