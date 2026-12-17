# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""PostMath work conservation and launch-list parity for composed simulator cases."""

from dataclasses import replace
from math import prod

import pytest
from _support.clean_step import build_clean_spec, compile_clean_step, compose_clean_case
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.ops import precision_abi_for_gemm
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import (
    DefaultAbiCapabilityResolver,
    SourceLogicalAbi,
    load_cann_abi_snapshot,
)
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering.contractions import bind_floating_mla_transpose_bmm
from mindie_agent.sim.hub.lowering.kernel_spec import build_kernel_spec
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ResourceKey,
    RuntimeEnvSemantics,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import AbiPinBinding, KernelId
from mindie_agent.sim.ir.feature_plan import ResolvedMoeComm
from mindie_agent.sim.ir.hub_contracts import LayerQuantBinding, StackBindingPolicy
from mindie_agent.sim.ir.leaf_specs import (
    CollectiveKernelSpec,
    MoeDispatchKernelSpec,
    MxQuantEpilogueParams,
    VectorNormKernelSpec,
    group_quant_work,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_enums import parse_numeric_format
from mindie_agent.sim.ir.physical_plan import (
    FloatingTransposePrecision,
    _kernel_work_budget,
    abi_cube_work,
    kernel_work_totals,
)
from mindie_agent.sim.ir.subgraph_conservation import PrecisionTransition, SubgraphDemandLedger
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.execution.leaf_replay import LeafReplayPrograms
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.operators.mc2.leaf import MC2_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mx_quant_matrix import _matrix_operand
from mindie_agent.sim.prediction.program.recipes import ExecutionPrograms
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import DecodeRequest, VerifyRequest
from tests.sim.hub._fixtures import (
    StandaloneCase as _StandaloneCase,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _compile_step(model, hardware, **options):
    options.pop("scope", "body")
    tokens = options.pop("step_tokens", 1)
    enable_torch_compile = options.pop("enable_torch_compile", None)
    exclude_opts = tuple(options.pop("exclude_optimizations", ()))
    pkg_ev = options.pop("config_package_evidence", None)
    if isinstance(pkg_ev, dict) and pkg_ev.get("cann_ops_transformer") is False and "installed_providers" not in options:
        options["installed_providers"] = []
    raw_quant = options.get("quant")
    explicit_qspec = None
    if isinstance(raw_quant, QuantSpec):
        explicit_qspec = raw_quant
        options = {**options, "quant": explicit_qspec.name}
    elif isinstance(raw_quant, dict):
        raise TypeError("expected a QuantSpec or a preset name")
    spec = build_clean_spec(model, hardware, options={
        "admission_mode": _PROBE, "layers": 4, "dp": 2, "tp": 1, "ep": 2,
        "prompt_tokens": 512, "output_tokens": 8, "concurrency": 2, **options,
    })
    opt_updates: dict[str, object] = {}
    if enable_torch_compile is not None:
        opt_updates["torch_compile"] = bool(enable_torch_compile)
    if "mla_prolog_fusion" in exclude_opts:
        opt_updates["mlapo"] = False
    if explicit_qspec is not None:
        opt_updates["quant_spec"] = explicit_qspec
    if opt_updates:
        spec = replace(spec, opt=replace(spec.opt, **opt_updates))
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    proposals = scenario.speculation.proposal_tokens
    req: VerifyRequest | DecodeRequest
    if proposals > 0:
        req = VerifyRequest(bs=1, ctx=512, proposal_tokens=proposals)
    else:
        req = DecodeRequest(bs=max(1, int(tokens)), ctx=512)
    compiled = compile_logical_step(resolve_step(scenario, req))
    case = compiled.build_result.deployment.as_case()
    spine = CanonicalOriginSpine(case, resource_fusion=False)
    return case, spine, compiled


def _compile(model, hardware, **options):
    _, _, compiled = _compile_step(model, hardware, **options)
    return compiled.physical_plan


@pytest.mark.parametrize(("model", "quant"), [
    ("qwen3.6-35b-a3b", "fp8"),
    ("deepseek-v4.1-flash", "fp8"),
])
def test_a5_mc2_defaults_to_unfused_v3(model, quant):
    plan = _compile(model, _A5, quant=quant, moe_comm_mode="dynamic",
                    installed_providers=["cann_ops_transformer"])
    assert plan.feature_plan.value.moe.enable_fused_mc2 == 0
    for _, kernels in plan.kernels_by_rank:
        launches = {kernel.abi_binding.aclnn_symbol for kernel in kernels}
        assert {symbols.MoeDistributeDispatchV3, symbols.MoeDistributeCombineV3} <= launches
        assert any("GroupedMatmul" in symbol for symbol in launches)
        assert symbols.MegaMoe not in launches


def test_a5_rejected_megamoe_overrides_stale_runtime_metadata():
    downgraded = _compile("qwen3.6-35b-a3b", _A5, quant="fp8", moe_comm_mode="dynamic", enable_fused_mc2=3,
                          installed_providers=["cann_ops_transformer"])
    assert downgraded.feature_plan.value.moe.enable_fused_mc2 == 0
    assert all(kernel.abi_binding.aclnn_symbol != symbols.MegaMoe
               for _, kernels in downgraded.kernels_by_rank for kernel in kernels)
    with pytest.raises(ModelingError, match="cann_megamoe_fusion:MX-05"):
        _compile_step("qwen3.6-35b-a3b", "Ascend910B4", quant="w8a8", moe_comm_mode="dynamic", enable_fused_mc2=2,
                      installed_providers=["cann_ops_transformer"])
    # Keep the unrelated MX-04 conflict out of the stale MegaMoE metadata test.
    case, _, _ = _compile_step("qwen3.6-35b-a3b", _A5, quant="fp8", moe_comm_mode="dynamic",
                               multistream_shared_expert=False, installed_providers=["cann_ops_transformer"])
    effective_case = replace(
        case,
        runtime=replace(case.runtime, resolved_moe_comm=Slot.of(ResolvedMoeComm(3, True))),
    )
    spine = CanonicalOriginSpine(effective_case)
    step = StepRequest("decode", 1, 512, (1, 1), scope="body", admission_mode=_PROBE)
    invocation = spine.resolve_invocation(step)
    runtime = invocation.base.case.runtime
    assert runtime.resolved_moe_comm.value.enable_fused_mc2 == 0
    assert not runtime.resolved_moe_comm.value.mega_moe_supported
    assert effective_case.runtime.resolved_moe_comm.value.enable_fused_mc2 == 3
    assert effective_case.runtime.resolved_moe_comm.value.mega_moe_supported is True
    plan = spine.compile_physical_plan(invocation.program, invocation)
    assert plan.feature_plan.value.moe.enable_fused_mc2 == 0
    assert all(kernel.abi_binding.aclnn_symbol != symbols.MegaMoe
               for _, kernels in plan.kernels_by_rank for kernel in kernels)


def test_w8a8_force_eplb_active_weight_scale_banks():
    plan = _compile("qwen3.8-flash-next", _A5, quant="w8a8", dp=8, ep=8, scope="model",
                    enable_force_eplb=True, moe_comm_mode="mc2")
    assert plan.verify_work_conservation().value.is_clean
    # The W8A8 grouped SwiGLU call owns the gate/up weight banks. Each of
    # this model's ten live experts reads 2 * 640 FP32 scale elements.
    gates = {
        (replica, k.occurrence_key[-1]) for replica, kernels in plan.kernels_by_rank for k in kernels
        if k.abi_binding.aclnn_symbol == symbols.GroupedMatmulSwigluQuantWeightNzV2
    }
    assert len(gates) == 8 * 4
    scales = {
        (entry.replica, entry.source_id): demand
        for entry in plan.pre_contraction_demand.value.entries
        for demand in entry.scale_demands
        if (entry.replica, entry.source_id) in gates and demand.role == "weight"
    }
    assert scales.keys() == gates
    for demand in scales.values():
        assert len(demand.address_runs) == 10
        assert demand.required_physical_scale_bytes == 10 * 2 * 640 * 4


def test_glm_lmhead_tp_binds_hc_pre_residual():
    plan = _compile("glm-5.3-flash", _A5, quant="mxfp8", scope="model",
                    scoped_tp_config={"lmhead_tp": 2})
    calls = [kernel for _, kernels in plan.kernels_by_rank for kernel in kernels
             if kernel.abi_binding.aclnn_symbol == "_C_ascend.hc_pre"]
    assert calls
    assert all(call.input_ports[0].port_name == "x" and call.input_ports[0].producer_op_id for call in calls)


def test_a3_sparse_mla_accounts_for_q_absorb_scales():
    quant = replace(quant_preset("w8a8"), index_dtype="bf16", index_scale_dtype="none")
    _, _, compiled = _compile_step("deepseek-v3.2", _A3, layers=1, quant=quant, indexer_kv_dtype="auto",
                                   tp=2, dp=1, ep=1, exclude_optimizations=("mla_prolog_fusion",))
    plan = compiled.physical_plan
    absorb = next(kernel for _, kernels in plan.kernels_by_rank for kernel in kernels
                  if kernel.occurrence_key[-1].endswith(".q_absorb"))
    weight = next(port for port in absorb.input_ports if port.port_name == "weight")
    registry = DefaultLeafFamilyRegistry()
    bound = leaf_occurrence(absorb, registry)
    leaf = registry.lookup(bound).kernel.build_program(bound, plan.hardware_env)
    scale_reads = sum(access.logical_bytes * repeats for stage, repeats in leaf.stage_runs()
                      for access in stage.hbm_accesses
                      if access.direction == "read" and access.operand_port.present
                      and access.operand_port.value.value in {"scale_b", "weight_scale"})
    assert weight.dtype == "bf16" and weight.scale_bytes == scale_reads == 0
    assert absorb.spec.kind == "matrix"
    operand = _matrix_operand(absorb.spec, MxQuantEpilogueParams(), absorb.input_ports, weight, weight=True)
    assert operand.aux_bytes_per_out_channel == 0


def test_aligned_sequence_parallel_shard_owns_an_alias():
    plan = _compile("qwen3-30b-a3b", _A5, quant="bf16", scope="model",
                    tp=2, ep=2, dp=1, sp=True, step_tokens=2,
                    graph_capture_mode="full_decode_only")
    assert any(witness.occurrence[-1].endswith("sp_shard") for witness in plan.structural_aliases)
    assert plan.verify_work_conservation().value.is_clean


@pytest.mark.parametrize(("hardware", "quant", "mode", "symbol"), [
    (_A3, "w8a8", 1, "_C_ascend.dispatch_ffn_combine"),
    (_A3, "w4a8", 1, "_C_ascend.dispatch_ffn_combine"),
    (_A3, "bf16", 1, "aclnnDispatchFFNCombineBF16"),
    (_A5, "mxfp8", 2, symbols.MegaMoe),
    (_A5, "mxfp8", 3, symbols.MegaMoe),
    (_A5, "w4a8_mxfp", 2, symbols.MegaMoe),
])
def test_fused_mc2_launches(hardware, quant, mode, symbol):
    _, _, compiled = _compile_step(
        "deepseek-v3.2", hardware, quant=quant, moe_comm_mode="dynamic",
        enable_torch_compile=hardware == _A3,
        enable_fused_mc2=mode,
        config_package_evidence={"cann_ops_transformer": mode != 1},
        installed_providers=["cann_ops_transformer"] if mode != 1 else [],
    )
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        layer = 3
        expert_ops = tuple(kernel.abi_binding.aclnn_symbol for kernel in kernels
                           if kernel.occurrence_key[-1].removeprefix(f"s0.l{layer}.") in {
                               "dispatch", "expert_up", "expert_act", "expert_swiglu",
                               "expert_down.quantize", "expert_down_quant", "expert_down",
                               "combine", "unpack", "pack.quantize",
                           } or (isinstance(kernel.spec, MoeDispatchKernelSpec)
                                 and kernel.occurrence_key[-1] == f"s0.l{layer}.join"))
        assert expert_ops == (symbol,)
        (fused,) = (kernel for kernel in kernels
                    if isinstance(kernel.spec, MoeDispatchKernelSpec)
                    and kernel.spec.stage == "fused_dispatch_ffn_combine")
        assert fused.spec.fused_mc2_mode == mode
        # One of two expert ranks is remote. Eight assignments return full
        # BF16 hidden vectors, irrespective of the compressed dispatch format.
        remote_rows = fused.spec.tokens * fused.spec.top_k // 2
        expected_return = remote_rows * fused.spec.hidden_size * 2
        assert fused.spec.combine_link_bytes == expected_return > 0
        if quant == "bf16":
            assert fused.spec.dispatch_link_bytes == expected_return
        else:
            assert 0 < fused.spec.dispatch_link_bytes < expected_return
        if quant == "w4a8":
            assert {dtype for dtype, _ in abi_cube_work(fused)} == {"int4"}
        if quant == "w4a8_mxfp":
            weights = {port.port_name: port for port in fused.input_ports if port.port_name in {"weight1", "weight2"}}
            assert set(weights) == {"weight1", "weight2"} and all(len(p.logical_shape) == 2 for p in weights.values())
            leaf = MC2_LEAF_DESCRIPTOR.kernel.build_program(fused, plan.hardware_env)
            # A8W4 stores packed FP4 and E8M0 planes, then converts
            # each bank to FP8 on AIV0 before the Cube reads it.
            for name, tensor in weights.items():
                rows, width = tensor.logical_shape
                assert tensor.physical_bytes == rows * width // 2
                assert tensor.scale_bytes == rows * width // 32
                cold = sum(a.miss_bytes * n for s, n in leaf.stage_runs() for a in s.hbm_accesses
                           if a.operand_port.present and a.operand_port.value.value == name)
                assert cold == tensor.physical_bytes + tensor.scale_bytes
            assert {dtype for dtype, _ in leaf.total_work.aic_flops} == {"mxfp8"}
            packed = next(port for port in fused.input_ports if port.port_name == "dispatch_source")
            rows, width = packed.logical_shape
            _, reductions = group_quant_work(rows, width, packed.scale_group_size)
            assert _kernel_work_budget(fused).work["vector_reduce", fused.spec.dtype] == reductions > 0


@pytest.mark.parametrize(("hardware", "quant", "model", "names", "ep", "also_check_quantized_input"), [
    (_A5, "w8a8", "deepseek-v4.1-flash", ("wo_a",), 2, True),
    (_A5, "w8a8", "deepseek-v3.2", ("v_expand",), 1, False),
    (_A3, "w4a8", "deepseek-v4-flash-0731", ("wo_a",), 2, True),
    (_A3, "w4a8", "deepseek-v4.1-flash", ("wo_a",), 2, False),
])
def test_grouped_output_and_absorption_bind_floating_transpose_matmul(
    hardware, quant, model, names, ep, also_check_quantized_input,
):
    layers = 3 if ep > 1 else 1
    _, _, compiled = _compile_step(model, hardware, layers=layers, ep=ep, quant=quant)
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    for replica, kernels in plan.kernels_by_rank:
        source = {n.op_id: n for n in dict(compiled.verified_program.graph.nodes_by_rank)[replica]}
        by_id = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
        expected = {f"s0.l{layer}.{name}" for layer in range(layers) for name in names}
        launches = {op_id for op_id in by_id if op_id.rsplit(".", 1)[-1] in names}
        assert launches == expected
        for op_id in sorted(launches):
            kernel = by_id[op_id]
            assert kernel.abi_binding.aclnn_symbol == "torch_npu.npu_transpose_batchmatmul"
            assert kernel.abi_binding.device_kernel_expansion == ("TransposeBatchMatMul",)
            assert tuple(port.dtype for port in kernel.input_ports) == ("bf16", "bf16")
            assert tuple(port.dtype for port in kernel.output_ports) == ("bf16",)
            assert all(by_id[dep].family != "quantize" for dep in kernel.data_deps)
            # The producer now declares BF16 for the transpose caller itself,
            # independently of the global model preset. A transition here would
            # claim quantized bytes that never existed in the source graph.
            node = source[op_id]
            q = node.quant
            assert q.input_format == q.weight_format == q.output_format == Slot.of(DTypeCode.BF16)
            assert not q.precision_abi_signature.present
            assert not kernel.floating_transpose_precision.present
            if also_check_quantized_input:
                _assert_explicit_transpose_transition(node, compiled.environment.hardware, quant, kernel)


def _assert_explicit_transpose_transition(node, hw, preset, kernel):
    role = node.execution.lowering.linear_role.value.value
    assert role == "mla.o_a"
    abi = precision_abi_for_gemm(quant_preset(preset), role, output_dtype="bf16")
    declared = replace(
        node,
        quant=replace(
            node.quant, linear_method=Slot.of(abi.linear_method),
            precision_abi_signature=Slot.of(abi.abi_signature),
            input_format=Slot.of(parse_numeric_format(abi.input_dtype)),
            weight_format=Slot.of(parse_numeric_format(abi.weight_dtype)),
            weight_dtype=Slot.of(parse_dtype_code(abi.weight_dtype)),
            activation_format=Slot.of(parse_dtype_code(abi.input_dtype)),
            compute_format=Slot.of(parse_numeric_format(abi.compute_dtype)),
        ),
        execution=replace(node.execution, matrix=Slot.of(replace(
            node.execution.matrix.value, quant_category=Slot.of(ResourceKey(role)),
        ))),
    )
    witnesses: dict[tuple[int, str], FloatingTransposePrecision] = {}
    rebound, = bind_floating_mla_transpose_bmm(0, (declared,), hw, witnesses)
    assert witnesses == {(0, node.op_id): FloatingTransposePrecision(
        PrecisionTransition(DTypeCode.INT8, DTypeCode.BF16),
        PrecisionTransition(DTypeCode.INT8 if preset == "w8a8" else DTypeCode.INT4, DTypeCode.BF16),
    )}
    assert rebound.quant.linear_method.value == "dense"
    assert rebound.quant.input_format == rebound.quant.weight_format == Slot.of(DTypeCode.BF16)
    weight, = (p for p in kernel.input_ports if p.port_name == "weight")
    assert rebound.quant.packed_weight_bytes.value == 2 * prod(weight.logical_shape)
    assert rebound.logical_outputs == node.logical_outputs


def test_unfused_moe_preserves_expert_and_shared_compute():
    _, _, compiled = _compile_step("deepseek-v3.2", _A3, quant="w8a8", enable_fused_mc2=2,
                                   enable_torch_compile=False, config_package_evidence={"cann_ops_transformer": False})
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    for _, kernels in plan.kernels_by_rank:
        scope = "s0.l3."
        ops = {kernel.occurrence_key[-1].removeprefix(scope): kernel for kernel in kernels
               if kernel.occurrence_key[-1].startswith(scope)}
        assert {"dispatch", "expert_up", "expert_down", "shared.gate_up", "shared.down"} <= ops.keys()
        assert any("Combine" in kernel.abi_binding.aclnn_symbol for kernel in ops.values())
        assert {"expert_swiglu", "expert_down_quant"} & ops.keys()
        assert all(kernel.abi_binding.abi_id != symbols.MegaMoe for kernel in ops.values())
        replica = kernels[0].occurrence_key[0]
        for name in ("expert_up", "expert_down", "shared.gate_up", "shared.down"):
            matches = tuple(entry for entry in plan.pre_contraction_demand.value.entries
                            if entry.replica == replica and entry.source_id == scope + name)
            assert sum(entry.required_aic_flops for entry in matches) == kernel_work_totals(ops[name])[0] > 0


@pytest.fixture(scope="module")
def a5_environment():
    case = compose_clean_case("deepseek-v4.1-flash", _A5, options={"layers": 1, "admission_mode": _PROBE})
    _, env, _, _ = compile_clean_step(case, StepRequest("decode", 1, 512, 1, admission_mode=_PROBE))
    return env


@pytest.mark.parametrize(("mode", "eligible", "providers", "reason"), [
    (2, True, (), "optional_package_unavailable"),
    (2, False, ("cann_ops_transformer",), "ineligible_arch_or_geometry"),
    (9, True, ("cann_ops_transformer",), "unsupported_fused_mc2_mode"),
])
def test_contracted_moe_cannot_bind_transport(a5_environment, mode, eligible, providers, reason):
    hw = a5_environment.hardware
    snapshot = load_cann_abi_snapshot("A5", installed_providers=("cann_ops_transformer",))
    node = LogicalOpNode("fused", "megamoe", 0, "decode", (), (), (), (), "moe_transport",
                         logical_attrs=LogicalOpAttributes(enable_fused_mc2=Slot.of(mode), ep=Slot.of(2),
                                                           megamoe_geometry_eligible=Slot.of(eligible)))
    quant = LayerQuantBinding(0, "bf16", "bf16", "mxfp8", "mxfp8", DTypeCode.MXFP8, "stack_default")
    with pytest.raises(UnmodeledCapabilityError, match=reason):
        DefaultAbiCapabilityResolver().resolve_abi(
            logical_op=node, hw=replace(hw, runtime_env=Slot.of(RuntimeEnvSemantics(
                parse_cann_version("9.3"), installed_providers=providers,
            ))),
            cann_abi_snapshot=snapshot, quant_binding=quant, requested_layout="ND",
            stack_policy=StackBindingPolicy("vllm-ascend", "decode", "colocated",
                                            (AbiPinBinding("fused", KernelId("alltoall")),)),
        )


@pytest.mark.parametrize(("quant", "layout"), [("bf16", "NZ"), ("int8", "ND"), ("int8", "NZ")])
def test_contracted_grouped_swiglu_cannot_bind_bare_gemm(a5_environment, quant, layout):
    env = a5_environment
    node = LogicalOpNode(
        "fused", "grouped_moe", 0, "decode", (), (), (), (), "matrix",
        logical_attrs=LogicalOpAttributes(abi=Slot.of(SourceLogicalAbi(swiglu_boundary=Slot.of("grouped_epilogue")))),
    )
    binding = LayerQuantBinding(0, "bf16", "bf16", quant, quant, parse_dtype_code(quant), "stack_default")
    with pytest.raises(UnmodeledCapabilityError, match="caller_abi_unavailable"):
        DefaultAbiCapabilityResolver().resolve_abi(
            logical_op=node, hw=env.hardware, cann_abi_snapshot=env.abi_snapshot, quant_binding=binding,
            requested_layout=layout, stack_policy=StackBindingPolicy(
                "vllm-ascend", "decode", "colocated", (AbiPinBinding("fused", KernelId("grouped_matmul")),),
            ),
        )


@pytest.mark.parametrize("unknown_family", ["unknown_family"])
def test_unknown_family_rejected_by_compiler_and_leaf_replay(unknown_family):
    case, _, compiled = _compile_step("deepseek-v3.2", _A3, layers=1, ep=1, quant="bf16")
    plan = compiled.physical_plan
    kernel = next(kernel for _, kernels in plan.kernels_by_rank for kernel in kernels
                  if isinstance(kernel.spec, VectorNormKernelSpec))
    shape = (1, 32)
    tensor = TensorSpec("x", shape, DTypeCode.BF16, 64)
    node = LogicalOpNode("unknown", unknown_family, 0, "decode", (tensor,), (tensor,), (), (), "custom")
    with pytest.raises(ModelingError, match="unmatched_lowering_op_family:unknown:unknown_family"):
        build_kernel_spec(node, compiled.verified_program.graph, kernel.abi_binding, ())
    with pytest.raises(ModelingError, match="unmatched_lowering_op_family:unknown:unknown_family"):
        LeafReplayPrograms(ExecutionPrograms(), _StandaloneCase(case.machine, runtime=case.runtime)).physical_logical(
            node, Geometry(compute_units=1),
        )


@pytest.fixture(scope="module")
def owner_plans():
    _, spine, compiled = _compile_step("deepseek-v4.1-flash", _A5, layers=1, quant="w8a8")
    built_graph = compiled.build_result
    shared = spine.compile_logical_program(
        compiled.verified_program,
        environment=compiled.environment,
        request=built_graph.request,
        request_views=dict(built_graph.request.requests_by_replica),
        reuse_ranks=True,
        resource_fusion=False,
    )
    independent = spine.compile_logical_program(
        compiled.verified_program,
        environment=compiled.environment,
        request=built_graph.request,
        request_views=dict(built_graph.request.requests_by_replica),
        reuse_ranks=False,
        resource_fusion=False,
    )
    assert shared.kernels_by_rank == independent.kernels_by_rank
    assert shared.subgraph_demand == independent.subgraph_demand
    assert shared.pre_contraction_demand == independent.pre_contraction_demand
    assert shared.verify_work_conservation() == independent.verify_work_conservation()
    return shared, independent


@pytest.mark.parametrize("plan_index", [0, 1], ids=("reuse", "independent"))
def test_nonfirst_owner_rejects_deleted_repeated_and_wrong_role_supply(owner_plans, plan_index):
    plan = owner_plans[plan_index]
    (first, (rank, kernels)) = plan.kernels_by_rank
    matrix = next(kernel for kernel in kernels if kernel.spec.kind == "matrix")
    mutations = (
        (tuple(replace(kernel, spec=replace(kernel.spec, m=0))
               if kernel is matrix else kernel for kernel in kernels), "semantic_work_deficit"),
        (tuple(kernel for kernel in kernels if kernel is not matrix), "missing_demand_coverage"),
        ((*kernels, matrix), "duplicate_kernel_supply"),
        (tuple(replace(kernel, spec=CollectiveKernelSpec()) if kernel is matrix else kernel for kernel in kernels),
         "ineligible_compute_supply"),
        (tuple(replace(kernel, spec=VectorNormKernelSpec(variant="pointwise_alu", rows=1024, width=1024))
               if kernel is matrix else kernel for kernel in kernels), "ineligible_compute_supply"),
    )
    for changed, reason in mutations:
        with pytest.raises(ModelingError, match=rf"post_lowering_work_conservation_violation:{reason}:replica=1"):
            replace(plan, kernels_by_rank=(first, (rank, changed))).verify_work_conservation()
    demand = plan.pre_contraction_demand.value
    entries = tuple(replace(entry, semantic_work=tuple(replace(item, kind="attention_pv")
                                                      for item in entry.semantic_work))
                    if entry.replica == 1 and entry.source_id == matrix.occurrence_key[-1] and entry.required_aic_flops
                    else entry for entry in demand.entries)
    wrong_role = SubgraphDemandLedger.from_entries(entries)
    with pytest.raises(ModelingError, match=r"post_lowering_work_conservation_violation:semantic_work_deficit:replica=1"):
        replace(plan, pre_contraction_demand=Slot.of(wrong_role), execution_envelope=Slot()).verify_work_conservation()


def test_a3_bf16_lightning_indexer_has_one_launch_per_layer():
    plan = _compile("glm-5", _A3, layers=1, ep=1, quant="w8a8", indexer_kv_dtype="bf16")
    for _, kernels in plan.kernels_by_rank:
        indexers = tuple(kernel for kernel in kernels if kernel.spec.kind == "sparse_indexer")
        assert tuple(kernel.abi_binding.aclnn_symbol for kernel in indexers) == (symbols.LightningIndexer,)
        assert indexers[0].spec.query_dtype == "bf16"
        assert not any(
            "index" in kernel.occurrence_key[-1]
            and not kernel.occurrence_key[-1].endswith(".index_q.quantize")
            and kernel.family == "quantize"
            for kernel in kernels
        )


@pytest.mark.parametrize("scale_role", ["weight", "activation"])
def test_frozen_scale_removal_fails_with_rebuilt_operand_ledger(owner_plans, scale_role):
    plan, _ = owner_plans
    rank, kernels = plan.kernels_by_rank[0]
    source, operand = next(
        (kernel, port) for kernel in kernels for port in kernel.input_ports
        if (port.port_name == "weight" and port.scale_dtype == "bf16" if scale_role == "weight" else port.scales.bound_port)
        and any(
            entry.semantic_role.endswith(f":{scale_role}_scale")
            for entry in plan.pre_contraction_demand.value.demand_for(*kernel.occurrence_key)
        )
    )
    if scale_role == "weight":
        inputs = tuple(
            replace(port, scales=replace(port.scales, kind="none", dtype="", shape=(), byte_count=0))
            if port is operand else port
            for port in source.input_ports
        )
    else:
        inputs = tuple(port for port in source.input_ports if port.port_name != operand.scales.bound_port)
    mutated = replace(
        plan, subgraph_demand=Slot.of(SubgraphDemandLedger.from_entries(())),
        kernels_by_rank=((rank, tuple(replace(kernel, input_ports=inputs) if kernel is source else kernel
                                     for kernel in kernels)), *plan.kernels_by_rank[1:]),
    )
    with pytest.raises(ModelingError, match=r"^post_lowering_work_conservation_violation:scale_bytes_deficit:"):
        mutated.verify_work_conservation()


@pytest.mark.parametrize("hardware", [_A3, _A5])
@pytest.mark.parametrize("tp", [1, 2])
def test_local_tp_restores_target_and_draft_logits(hardware: str, tp: int) -> None:
    plan = _compile(
        "deepseek-v3.2", hardware, quant="bf16", scope="model", moe_comm_mode="alltoall", tp=tp, ep=2 * tp,
        scoped_tp_config={"lmhead_tp": 2}, spec_method="mtp", mtp_proposal_tokens=1,
        mtp_acceptance_length=1.5,
    )
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        by_id = {k.occurrence_key[-1]: k for k in kernels}
        # Follow the actual published ports. A sharded draft GEMM no longer
        # publishes proposals until the exchange has restored the vocabulary.
        for port, valid in (("logits", 2), ("proposals", 1)):
            head, = (k for k in kernels if isinstance(k.spec, CollectiveKernelSpec)
                     and k.output_ports[0].port_name == port)
            assert head.output_ports[0].logical_shape == (valid, 129280)
            restore = head
            if tp > 1:
                assert head.abi_binding.aclnn_symbol == "HcclAllGather"
                assert len(head.hccl_group.value.ranks) == tp
                restore = by_id[head.input_ports[0].producer_op_id]
            matmul = by_id[restore.input_ports[0].producer_op_id]
            gather = by_id[matmul.input_ports[0].producer_op_id]
            tail = (gather, matmul, restore)
            assert tuple(k.abi_binding.aclnn_symbol for k in tail) == ("HcclAllGather", symbols.Matmul, "HcclAlltoAll")
            assert gather.hccl_group.value.ranks == restore.hccl_group.value.ranks == (0, tp)
            rows, local_vocab = matmul.output_ports[0].logical_shape
            assert (rows, local_vocab) == (valid * 2, 129280 // (tp * 2))
            assert matmul.input_ports[1].logical_shape == (local_vocab, 7168)
            assert gather.output_ports[0].logical_shape == matmul.input_ports[0].logical_shape == (rows, 7168)
            assert restore.output_ports[0].logical_shape == (rows // 2, 2 * local_vocab)
