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
from typing import get_type_hints

import pytest
from mindie_agent.contracts.ir.capability import (
    QualificationContext,
    QualifiedPolicy,
    ResolvedDeploymentBinding,
)
from mindie_agent.sim.compose.runtime import (
    bind_prefill_cache_store,
    finalize_compilation_spine,
    sync_case_lowerings_from_plan,
)
from mindie_agent.sim.feature_mechanisms import (
    MECHANISM_CATALOG,
    MechanismContext,
    RuntimeStackProfile,
    register_runtime_stack,
    resolve_runtime_stack,
)
from mindie_agent.sim.ir.bindings import CacheDtypeBinding, canonical_sha256
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR
from mindie_agent.sim.ir.linear_sharding import (
    AxisPartition,
    MeshAxisSpec,
    MeshTopology,
    ParameterNodeSelector,
    ParameterShardingRule,
    PerLinearShardingPolicy,
    WidthExpr,
)
from mindie_agent.sim.ir.stack_protocol import stack_wire_codec
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.checkpoint import (
    CheckpointProvenance,
    CheckpointQuantMap,
    TensorQuantRule,
)
from mindie_agent.sim.schema.common import ModelingError, capture_keys
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import IterationSchedulerState, LaunchConfigIngress
from mindie_agent.sim.stacks.diffusion_native.adapter import DiffusionNativeStackAdapter
from mindie_agent.sim.stacks.protocol import ServingStackAdapter
from mindie_agent.sim.stacks.registry import (
    STACK_MANIFEST_SCHEMA,
    ManifestStackAdapter,
    RuntimeStackRegistry,
    get_serving_stack,
    register_stack,
    unregister_stack,
)
from mindie_agent.sim.stacks.registry import ServingStackAdapter as RegistryServingStackAdapter
from mindie_agent.sim.stacks.vllm_ascend.capability_catalog import (
    FrameworkCapabilityCatalog,
)
from mindie_agent.sim.stacks.vllm_ascend.profiles import shipping_collective_policy

_MODEL = ModelSpec("test-model", layers=1, hidden_size=64, num_heads=2, head_dim=32, intermediate_size=128, vocab_size=16)
_HARDWARE = Hardware("test-device", ())
_PARALLEL = ParallelSpec()
_CHECKPOINT = CheckpointQuantMap(CheckpointProvenance("test/checkpoint", "unquantized_native"), native_float_dtype="bf16")


class _SecondStack(ManifestStackAdapter):
    stack_id = "second_stack"
    stack_label = "second-stack"
    default_stack_revision = "test-1"

    def __init__(self):
        super().__init__({
            "schema": STACK_MANIFEST_SCHEMA,
            "stack_id": self.stack_label,
            "manifest_revision": self.default_stack_revision,
            "supported_domains": ["llm"],
            "supported_hardware_backends": ["generic"],
            "capture_mode": "piecewise",
            "default_track": "shipping",
        })

    def capability_catalog(self, stack_revision="test-1"):
        return FrameworkCapabilityCatalog(
            self.stack_id, stack_revision, (("prefill", "eager"), ("decode", "piecewise")),
        )

    def decode_launch_config(self, raw_input):
        return (LaunchConfigIngress(self.stack_id, "test", str(raw_input), "", _PARALLEL),)

    def qualify_policy(self, policy, ctx):
        return QualifiedPolicy(True, canonical_sha256(policy))

    def resolve_deployment_binding(self, qualified, ctx):
        capture = self.capability_catalog(ctx.stack_revision).default_capture_by_phase
        return ResolvedDeploymentBinding(
            qualified.effective_policy_sha256, self.stack_id, ctx.stack_revision, ctx.role, ctx.hw_arch, (), capture,
        )

    def emit_launch_bundle(self, plan, binding):
        return {"stack.conf": dict(binding.capture_mode_by_phase)["decode"]}

    def verify_launch_bundle(self, bundle, plan, binding):
        if bundle != self.emit_launch_bundle(plan, binding):
            raise ModelingError("test_launch_bundle_mismatch")
        return {"launch_status": "verified"}


def test_legacy_runtime_fields_and_scalar_recipe_normalize_at_ingress():
    raw = {
        "all2all_backend": "deepep_low_latency",
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [8]},
        "metadata": [["additional_config", {"enable_dbo": False}]],
        "kernels": {"lowerings": {"mla_prolog": "vllm_ascend_mla_prolog_v3"}},
    }
    normalized = stack_wire_codec().normalize_wire(raw)
    assert normalized["metadata"]["stack_extra_config"] == {"dual_batch_overlap": False}
    runtime = Software.from_mapping({key: value for key, value in raw.items() if key != "metadata"})

    assert runtime.graph_capture_mode == "full"
    assert runtime.graph_capture_keys == (8,)
    assert runtime.sharding_overrides.all2all_backend == "ep_alltoall_low_latency"
    assert runtime.stack_context.captured_execution_mode == "DECODE_ONLY_GRAPH_CAPTURE"
    assert runtime.kernels["lowerings"]["mla_prolog"] == "ascend_mla_prolog_v3"


def _options(adapter, requested=()):
    return adapter.resolve_options(
        _MODEL, _HARDWARE, _PARALLEL, role="colocated", track="shipping",
        requested_options=dict(requested), field_origins={},
    )


def test_second_stack_registers_and_projects_its_own_capture_rule():
    registry = RuntimeStackRegistry(auto_discover=False)
    plugin = register_stack(_SecondStack(), registry=Slot.of(registry))
    assert isinstance(plugin, ServingStackAdapter)
    assert RegistryServingStackAdapter is ServingStackAdapter
    serving = get_serving_stack("second_stack", registry=Slot.of(registry))
    assert serving is registry.resolve_for_scenario(Slot.of("second-stack"), hardware_family=Slot.of("generic"))
    context = QualificationContext(
        serving.stack_id, serving.default_stack_revision, "shipping", "decode", "colocated", "generic", (),
    )
    qualified = serving.qualify_policy(EngineFeatureEssenceIR(), context)
    binding = serving.resolve_deployment_binding(qualified, context)
    bundle = serving.emit_launch_bundle({}, binding)
    assert serving.verify_launch_bundle(bundle, {}, binding) == {"launch_status": "verified"}
    assert serving.decode_launch_config("model")[0].model_ref == "model"

    options = _options(plugin)
    quant = plugin.resolve_quant_instantiation(
        _MODEL, _CHECKPOINT, _HARDWARE, _PARALLEL, options, role="colocated", phase="decode",
    )
    plan = plugin.select_lowering_plan(_MODEL, quant, _HARDWARE, _PARALLEL, options)
    case = {"runtime": {"stack_context": {"stack_id": serving.stack_id}, "enable_torch_compile": False}}
    sync_case_lowerings_from_plan(case, plan)
    runtime = case["runtime"]
    assert runtime["graph_capture_mode"] == "piecewise"
    assert runtime["graph_capture_keys"] == []
    assert runtime["piecewise_capture_keys"] == list(options.capture_rule.value.piecewise_keys)
    parsed = Software.from_mapping(runtime)
    assert parsed.execution_overrides.execution_policy.value.captured_execution_mode == Slot.of("PIECEWISE")
    assert runtime["enable_torch_compile"] is runtime["enable_npugraph_ex"] is False
    assert "compilation_config" not in runtime
    assert "additional_config" not in runtime["metadata"]


def test_decode_capture_keeps_its_buckets_when_compiler_is_disabled():
    runtime = {
        "metadata": {"stack_id": "vllm-ascend", "draft_proposal_tokens": 1},
        "max_num_seqs": 8,
        "enable_torch_compile": False,
    }
    context = MechanismContext(_MODEL, "a5", "a5", {"tp": 1}, frozenset(), {})
    MECHANISM_CATALOG["aclgraph_decode_capture"].apply(runtime, context)
    assert "graph_capture_mode" not in runtime
    finalize_compilation_spine(runtime, raw_eager=False)
    assert Software.from_mapping(runtime).stack_context.captured_execution_mode == "DECODE_ONLY_GRAPH_CAPTURE"
    assert runtime["graph_capture_keys"] == list(capture_keys(8, 1))
    assert runtime["enable_torch_compile"] is runtime["enable_npugraph_ex"] is False


def test_profile_registration_uses_canonical_aliases_and_unregistration():
    profile = RuntimeStackProfile("registered_profile", "test/repository")
    register_runtime_stack(profile)
    try:
        assert resolve_runtime_stack("registered-profile") is profile
    finally:
        unregister_stack(profile.name)
    with pytest.raises(ModelingError, match="unknown_runtime_stack"):
        resolve_runtime_stack(profile.name)


def test_local_projection_eligibility_consumes_typed_per_linear_sharding():
    mesh = MeshTopology((MeshAxisSpec("tp", 4),), rank_count=4)
    rule = ParameterShardingRule(
        ParameterNodeSelector("attn.q_proj"),
        (AxisPartition(0, "tp", WidthExpr("axis_div", Slot.of("tp"), divisor=2)),),
    )
    mechanism = MECHANISM_CATALOG["local_projection_tp"]
    context = MechanismContext(_MODEL, "a5", "a5", {"tp": 1}, frozenset(), {})
    assert not mechanism.eligible(context)
    assert mechanism.eligible(replace(context, options={
        "sharding_policy": PerLinearShardingPolicy((rule,)), "mesh_topology": mesh,
    }))


def test_cache_dtype_binding_and_layer_cache_abi_are_distinct():
    assert get_type_hints(bind_prefill_cache_store)["abi"] is CacheDtypeBinding
    assert "pool_region" in get_type_hints(CacheStateABI)
    assert "kv_pool_regions" in get_type_hints(CacheDtypeBinding)


@pytest.mark.parametrize("role", ("colocated", "pd_disaggregated", "pd_prefill", "pd_decode"))
def test_a5_collectives_publish_ccu_sched_for_every_role(role):
    assert shipping_collective_policy("a5", role=Slot.of(role)).value["process_env_mode"] == "CCU_SCHED"


def test_diffusion_stage_capture_and_wan22_weight_switch():
    adapter = DiffusionNativeStackAdapter()
    requested = {"diffusion_options": {
        "denoise_timesteps": 8, "wan22_weight_switch_step": 3,
        "latent_patches": 8, "cfg_branches": 2, "text_encode_tokens": 4,
        "include_text_encode": True, "include_vae_decode": True,
    }}
    checkpoint = replace(_CHECKPOINT, rules=(
        TensorQuantRule("transformer.transformer_blocks.0.attn.qkv_proj", "FLOAT"),
        TensorQuantRule("transformer_2.transformer_blocks.0.attn.qkv_proj", "W8A8_DYNAMIC"),
        TensorQuantRule("text_encoder.proj", "FLOAT"),
        TensorQuantRule("vae.proj", "FLOAT"),
    ))
    base_state = IterationSchedulerState(
        0, ready_request_ids=("high", "low"), request_progress=(("high", 2, 6), ("low", 3, 5)),
        max_num_seqs=2, max_num_batched_tokens=32,
    )
    for phase, tokens in (("text_encode", 4), ("denoise_step", 16), ("vae_decode", 8)):
        options = _options(adapter, requested | {"phase": phase})
        assert options.capture_rule.value.full_keys == (tokens,)
        assert dict(options.effective_mechanisms)["active_phases"] == ("text_encode", "denoise_step", "vae_decode")
        quant = adapter.resolve_quant_instantiation(
            _MODEL, checkpoint, _HARDWARE, _PARALLEL, options, role="colocated", phase=phase,
        )
        assert quant.kv_cache_abi == quant.index_cache_abi == quant.recurrent_state_abi == ()
        iteration = adapter.plan_iteration(_MODEL, base_state, options, phase=phase)
        assert all(view.q_len == tokens and view.phase == phase for view in iteration.requests)
        if phase == "denoise_step":
            ports = dict(quant.port_abis)
            assert ports["high_noise", 0, "attn.qkv_proj"] != ports["low_noise", 0, "attn.qkv_proj"]
            assert [(view.request_id, view.execution_mode) for view in iteration.requests] == [
                ("high", "denoise_timestep.high_noise"),
            ]
            low = adapter.plan_iteration(_MODEL, replace(base_state, ready_request_ids=("low",)), options, phase=phase)
            assert low.requests[0].execution_mode == "denoise_timestep.low_noise"
        else:
            assert {coordinate[0] for coordinate, _ in quant.port_abis} == {
                "text_encoder" if phase == "text_encode" else "vae",
            }
            assert len(iteration.requests) == 2


def test_rt_s1b_adapter_bridge_dit_recipes_fresh_register_cache_and_raw_eager():
    import subprocess
    import sys

    from mindie_agent.sim.compose import compose_case
    from mindie_agent.sim.feature_mechanisms import (
        MECHANISM_CATALOG,
        MechanismContext,
        default_stack_registry,
        resolve_runtime_stack,
    )
    from mindie_agent.sim.prediction.frontend.software_bindings import select

    # P0-1: every Hunyuan lowering has a logical or physical binding.
    dit = compose_case("hunyuan-video-dit", hardware="Ascend950DT_9582", layers=1, tp=1)
    bindings = dit["runtime"]["kernels"]["lowerings"]
    assert bindings and all(select(bindings, selector) is not None for selector in bindings)

    # P0-2a: fresh-process register_runtime_stack succeeds regardless of import order
    proc = subprocess.run(
        [sys.executable, "-c",
         "from mindie_agent.sim.feature_mechanisms import RuntimeStackProfile, register_runtime_stack, resolve_runtime_stack;"
         "register_runtime_stack(RuntimeStackProfile('custom-fresh', 'r'));"
         "assert resolve_runtime_stack('custom-fresh').name == 'custom-fresh'"],
        capture_output=True, text=True, check=True,
    )
    assert proc.returncode == 0

    # P0-2b: resolve_runtime_stack caches packaged manifests (identical object)
    assert resolve_runtime_stack("vllm-ascend") is resolve_runtime_stack("vllm-ascend")

    # P0-2c: raw_eager preserves default_track='eager', decode_capture_mode='none', repository='eager-baseline'
    raw_spec = default_stack_registry().get("raw_eager")
    assert (raw_spec.default_track, raw_spec.decode_capture_mode, raw_spec.repository) == ("eager", "none", "eager-baseline")

    # P1-3c: enable_fused_mc2 == 0 in metadata['additional_config'] blocks cann_megamoe_fusion
    rt = {"metadata": {"fused_dispatch_level": 0}}
    ctx = MechanismContext(model={}, arch="a5", sku="Ascend950DT_9582", parallel={"tp": 4, "ep": 4}, options={"enable_fused_mc2": 0}, caller_explicit=frozenset())
    MECHANISM_CATALOG["cann_megamoe_fusion"].apply(rt, ctx)
    assert rt["metadata"].get("fused_dispatch_level") != 3
