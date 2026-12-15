# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import json
from dataclasses import replace
from pathlib import Path

import pytest
from _support.clean_step import build_clean_spec, compile_clean_step, compose_clean_case
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_OFFICIAL_TRACK_PINS,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.profiler.reconcile import read_kernel_details
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.results import (
    _device_kernel_launches,
    resolve_operator_kernel_binding,
)
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.runtime_bridge import _resolve_providers
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import HardwareTarget, RuntimeEnv, SimulationSpec, VerifyRequest

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_FIXTURES = Path(__file__).resolve().parents[2] / "profiler" / "fixtures"


def _plan(model, sku, *, stack_pin=None, evaluate=False, request=None, **options):
    opts = {"admission_mode": _PROBE, "layers": 1, "quant": "bf16", **options}
    if stack_pin is not None:
        opts["stack_version"] = stack_pin.value
    case = compose_clean_case(model, sku, options=opts)
    proposals = opts.get("mtp_proposal_tokens", 0)
    tokens = 1 + int(proposals) if isinstance(proposals, int) and proposals > 0 else 1
    request = request or StepRequest("decode", tokens, 4096, 1, scope="model", admission_mode=_PROBE)
    spine, _, _, plan = compile_clean_step(case, request)
    plan.validate_executable_abis()
    if evaluate:
        assert spine.evaluate(plan, request.scope).summary.step_span_ns > 0
    return plan


@pytest.mark.parametrize("model", [
    "deepseek-v2-lite", "gemma-4-31b", "glm-4.5", "kimi-k3.1",
    "minimax-m3", "qwen3.6-35b-a3b", "step-5-preview",
])
def test_stage_e_catalog_family_launch_export(model):
    plan = _plan(model, _A3)
    launches = _device_kernel_launches(plan, 0)
    assert "MatMulV2" in launches
    if model != "qwen3.6-35b-a3b":
        assert "MatMulV3" not in launches
    assert "ReshapeAndCache" not in launches
    for kernel in plan.kernels_by_rank[0][1]:
        if kernel.abi_binding.abi_id == symbols.Matmul:
            binding = resolve_operator_kernel_binding(
                None, family=kernel.family, implementation=kernel.abi_binding.implementation_id,
                arch_family="A3", abi=kernel.abi_binding, require_executable=True,
            )
            assert binding is not None and binding.kernel_id == "MatMulV2"


@pytest.mark.parametrize(("arch", "matrix"), [("A3", ("MatMulV2",)), ("A5", ("MatMulV3",))])
def test_layer3_catalog_pins(arch, matrix):
    registry = resolve_abi_registry()
    expected = {
        symbols.Matmul: matrix,
        symbols.GroupedMatmulV4: ("GroupedMatmul",),
        "torch_npu.npu_dynamic_quant": ("DynamicQuantV2",) if arch == "A5" else ("DynamicQuant",),
        symbols.BlockSparseAttention: ("GenericBlockSparseAttention",),
        "_C_ascend.npu_scatter_pa_kv_cache": ("ScatterPaKvCache",),
        symbols.KvRmsNormRopeCacheV2: ("KvRmsNormRopeCache",),
    }
    for cann in STAGE_E_OFFICIAL_TRACK_PINS.values():
        assert {abi: registry.device_kernel_expansion(abi, arch, version=cann) for abi in expected} == expected
        assert registry.device_kernel_expansion(
            symbols.QuantMatmulV5, arch, version=cann, dtype_tuple=Slot.of(("int8", "int8")),
        ) == ("QuantBatchMatmulV3",)
        assert registry.device_kernel_expansion("aclnnScatterPaCache", arch, version=cann) == (
            ("ScatterPaCache",) if arch == "A5" else ()
        )
    assert "ReshapeAndCache" not in registry.known_device_kernels(arch)


def test_mxfp8_nz_device_expansion_matches_ordered_capture():
    observed = read_kernel_details(_FIXTURES / "r64_qbmm_dual_load" / "kernel_details.csv")
    expand = resolve_abi_registry().device_kernel_expansion(
        symbols.QuantMatmulV5, "A5", version=STAGE_E_OFFICIAL_TRACK_PINS[StackReleasePin.ASCEND_NIGHTLY],
        dtype_tuple=Slot.of(("fp8_e4m3fn", "fp8_e4m3fn")),
    )
    assert tuple(row.kernel_type for row in observed) == expand * 2


@pytest.mark.parametrize("sku", [_A3, _A5])
def test_minimax_four_kernel_dispatch(sku):
    launches = _device_kernel_launches(_plan("minimax-m3", sku, layers=4, evaluate=True), 0)
    for name in ("GemmaRmsNorm", "_minimax_qknorm_rope_cache_kernel",
                 "GenericBlockSparseAttentionMetadata"):
        assert name in launches
    if sku == _A3:
        assert "ClippedSwiglu" in launches
    else:
        assert "ClipByValueV2" in launches


def test_qwen_397b_mxfp8_kv_uses_qfa():
    plan = _plan("qwen3.5-397b-a17b", _A5, layers=4, tp=4, ep=4, quant="w4a8_mxfp", kv_cache_dtype="mxfp8")
    for rank, kernels in plan.kernels_by_rank:
        assert "GenericBlockSparseAttentionMetadata" not in _device_kernel_launches(plan, rank)
        assert "GenericBlockSparseAttention" not in _device_kernel_launches(plan, rank)
        assert any(kernel.logical_attrs.fa_quant_mode.text_or("") == "mxfp8_qfa"
                   and "qfa" in kernel.abi_binding.implementation_id for kernel in kernels)


def test_a3_glm_pcp_c8_decode_resolves_kv_quant_sfa():
    plan = _plan("glm-5.3-flash", _A3, layers=4, tp=2, ep=4, pcp=2, quant="w8a8", kv_cache_dtype="int8")
    kernels = plan.kernels_by_rank[0][1]
    assert any(kernel.abi_binding.device_kernel_expansion == ("KvQuantSparseFlashAttentionVllm",)
               for kernel in kernels)


@pytest.mark.parametrize(("sku", "dcp", "cache_dtype", "quant"), [
    (_A3, 1, "int8", "bf16"),
    (_A5, 2, "fp8", "w4a8_mxfp"),
    (_A5, 4, "int8", "w4a8_mxfp"),
])
def test_kimi_packed_sparse_mla_keeps_its_caller(sku, dcp, cache_dtype, quant):
    pin = StackReleasePin.ASCEND_NIGHTLY if sku == _A5 and cache_dtype == "fp8" else None
    plan = _plan("kimi-k3.1", sku, layers=4, tp=max(2, dcp), ep=max(2, dcp), dcp=dcp,
                 quant=quant, kv_cache_dtype=cache_dtype, indexer_kv_dtype=cache_dtype, stack_pin=pin, evaluate=True)
    for rank, kernels in plan.kernels_by_rank:
        launches = _device_kernel_launches(plan, rank)
        attention, = (kernel for kernel in kernels if kernel.occurrence_key[-1].endswith(".attn"))
        assert attention.abi_binding.device_kernel_expansion == ("KvQuantSparseFlashAttentionVllm",)
        assert attention.abi_binding.aclnn_symbol == symbols.KvQuantSparseFlashAttentionVllm
        if dcp > 1:
            assert "_pack_dcp_output_lse_kernel" in launches
        if sku == _A3:
            assert "QuantLightningIndexer" in launches
        if sku == _A5:
            assert {"LayerNormV4", "DynamicMxQuant", "RmsNormDynamicMxQuant"} <= set(launches)
            embedding, = (kernel for kernel in kernels if kernel.occurrence_key[-1] == "embedding")
            assert embedding.abi_binding.aclnn_symbol == "aclnnEmbedding"
            assert embedding.abi_binding.device_kernel_expansion in {("Embedding",), ("GatherV2",)}
            if cache_dtype == "fp8":
                expected = ("IndexerQuantCache", "VllmAscendQuantLightningIndexerV2", "KvQuantSparseFlashAttentionVllm")
                assert tuple(name for name in launches if name in expected) == expected
                indexer, = (kernel for kernel in kernels if kernel.abi_binding.abi_id == expected[1])
                assert tuple((port.port_name, port.dtype) for port in indexer.output_ports) == (
                    ("sparse_indices", "int32"), ("candidate_scores", "bf16"),
                )


def test_kimi_pcp2_float_sparse_mla_publishes_output_only():
    plan = _plan("kimi-k3.1", _A3, layers=4, tp=2, ep=2, pcp=2,
                 stack_pin=StackReleasePin.ASCEND_NIGHTLY, evaluate=True)
    launches = _device_kernel_launches(plan, 0)
    assert {"LayerNormV3", "RealDiv", "GatherV2"} <= set(launches)
    for _, kernels in plan.kernels_by_rank:
        attention, = (kernel for kernel in kernels if kernel.occurrence_key[-1].endswith(".attn"))
        assert attention.abi_binding.device_kernel_expansion == ("SparseFlashAttentionVllm",)
        assert tuple(port.port_name for port in attention.output_ports) == ("output",)


@pytest.mark.parametrize(("enabled", "launch"), [(False, "RecurrentKda"), (True, "_kda_recoverssm_verify_kernel")])
def test_kimi_recover_ssm_launch_follows_typed_switch(enabled, launch):
    spec = build_clean_spec("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "quant": "bf16", "spec_method": "dspark", "mtp_proposal_tokens": 2,
    })
    spec = replace(spec, speculation=replace(spec.speculation, recover_ssm=enabled))
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(resolve_step(scenario, VerifyRequest(bs=1, ctx=256, proposal_tokens=2)))
    plan = compiled.physical_plan
    suffix = ".recover_ssm" if enabled else ".recurrent_scan0"
    recurrent, = (kernel for kernel in plan.kernels_by_rank[0][1]
                  if kernel.occurrence_key[-1].endswith(suffix))
    assert recurrent.abi_binding.device_kernel_expansion == (launch,)
    assert recurrent.spec.kind == "recurrent"
    assert recurrent.spec.recover_ssm.present is enabled


@pytest.mark.parametrize("pin", STAGE_E_OFFICIAL_TRACK_PINS)
def test_explicit_stack_pins_keep_provider_default(pin):
    default_scenario = resolve_scenario(
        SimulationSpec(
            model="qwen3-8b",
            hardware=HardwareTarget(sku=_A5, num_devices=1),
            env=RuntimeEnv(stack="vllm-ascend", stack_pin=pin.value),
            admission_tier="structural_probe",
        ),
        enforce_production_admission=False,
    )
    assert "cann_ops_transformer" in _resolve_providers(default_scenario).installed_providers
    explicit_scenario = resolve_scenario(
        SimulationSpec(
            model="qwen3-8b",
            hardware=HardwareTarget(sku=_A5, num_devices=1),
            env=RuntimeEnv(stack="vllm-ascend", stack_pin=pin.value, installed_providers=frozenset()),
            admission_tier="structural_probe",
        ),
        enforce_production_admission=False,
    )
    assert not _resolve_providers(explicit_scenario).installed_providers


def test_deepseek_v41_classic_mtp_is_forbidden():
    assert load_model("deepseek-v4-flash-0731").auxiliary.value.mtp.present
    v41 = load_model("deepseek-v4.1-flash")
    assert v41.auxiliary.value.dspark.present
    assert not v41.auxiliary.value.mtp.present
    with pytest.raises(ModelingError, match=r"speculative_contract_method_archetype_mismatch:mtp!=dspark"):
        _plan("deepseek-v4.1-flash", _A3, spec_method="mtp", mtp_proposal_tokens=1)


def test_qwen_preview_alias_and_explicit_rc1_reach_ngp17():
    model = load_model("qwen4-exp-flash-next")
    assert model.name == load_model("qwen3.8-flash-next").name
    with pytest.raises(ModelingError, match=r"NGP#17:.*lastdim=160:requires_multiple_of_64"):
        _plan("qwen4-exp-flash-next", _A3, layers=24, n_routed_experts=64,
              quant="w8a8", tp=8, ep=8, sp=True, enable_flashcomm1=True,
              stack_pin=StackReleasePin.ASCEND_V0340RC1)


def test_audit_milestone_fails_closed_on_incomplete_negative_suite(tmp_path, capsys):
    manifest = tmp_path / "gate1.json"
    manifest.write_text(json.dumps({"cases": [{
        "case_id": "CPL-DSV41-CLASSIC-MTP-FORBIDDEN", "family": "DeepSeek",
        "model": "deepseek-v4.1-flash", "hardware": _A3,
        "stack_pin": StackReleasePin.ASCEND_V0340RC1.value,
        "options": {"layers": 1, "quant": "bf16", "spec_method": "mtp", "mtp_proposal_tokens": 1},
        "step": {"phase": "decode", "context": 4096, "scope": "model"},
        "expected_error": "speculative_contract_method_archetype_mismatch:mtp!=dspark",
    }]}), encoding="utf-8")
    from scripts.dev.audit_stage_e_launch_parity import main

    assert main([str(manifest), "--require-milestone"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["negative_probes"] == 1
    assert report["cases"][0]["passed"]
    assert not report["milestone_covered"]
