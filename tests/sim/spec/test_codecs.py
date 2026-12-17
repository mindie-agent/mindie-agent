# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contract tests for the 3 L0 codecs (sim.spec/1, sim.receipt/1 & sim.comparison/1,
sim.physical_plan/2) and full 64-model catalog spec/resolve completeness.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import pickle
import zlib
from pathlib import Path
from typing import Literal

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.hub.spine import evaluate_physical_plan
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.comparison import (
    COUNTERFACTUAL_ADMISSION_TIER,
    ComparedStep,
    CounterfactualArmRecord,
    IncrementalGainBreakdown,
    IncrementalMatrixEntry,
    MinimalNpuExperiment,
    ModelingComparison,
    PruningAuditEntry,
)
from mindie_agent.sim.ir.modeling_contracts import Bottleneck, GapBreakdown
from mindie_agent.sim.model_catalog import BUILTIN_MODEL_KEYS, CATALOG_MODEL_KEYS
from mindie_agent.sim.resolve import (
    compute_resident_memory,
    resolve_scenario,
    resolve_step,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec import (
    COMPARISON_SCHEMA_VERSION,
    PHYSICAL_PLAN_SCHEMA_VERSION,
    RECEIPT_SCHEMA_VERSION,
    SPEC_SCHEMA_VERSION,
    UNSET,
    DecodeRequest,
    DenoiseRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    ProfilerEvidence,
    ProfilerSequenceEvidence,
    ProfilerStepEvidence,
    RuntimeEnv,
    SimDiagnosticError,
    SimulationSpec,
    SpeculationSpec,
    VerifyRequest,
    WorkloadSpec,
    decode_comparison,
    decode_physical_plan,
    decode_receipt,
    decode_spec,
    encode_comparison,
    encode_physical_plan,
    encode_receipt,
    encode_spec,
    from_launch,
    inspect_physical_plan_header,
    read_comparison,
    read_physical_plan,
    read_receipt,
    read_spec,
    spec_to_dict,
    write_comparison,
    write_physical_plan,
    write_receipt,
    write_spec,
)


def _full_spec() -> SimulationSpec:
    return SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(
            sku="Ascend950DT_9582",
            num_devices=16,
            ranks_per_node=8,
            topology_preset="superpod_8",
            superpod_size=64,
        ),
        parallel=ParallelSpec(
            tp=8,
            dp=2,
            ep=16,
            pp=1,
            pcp=1,
            dcp=1,
            sp=False,
            scoped_tp=(("lm_head", 4),),
            shared_expert_dp=False,
            redundant_experts_per_rank=0,
            pcp_o_proj_weight_sharding=False,
            dcp_q_replicate=False,
        ),
        env=RuntimeEnv(
            stack="vllm_ascend",
            stack_pin="nightly",
            cann_version="9.3.0",
            hccl_op_expansion_mode="CCU_SCHED",
            hccl_algorithms=(("allreduce", "ring"),),
            hccl_buffsize_mib=0,
            hccl_buffsize_ep_mib=2048,
            hccl_intra_roce_enable=False,
            hccl_intra_pcie_enable=True,
            task_queue_level=0,
            allocator_settings=(("expandable_segments", "True"),),
            installed_providers=frozenset({"cann_ops_megamoe", "cann_ops_mla"}),
            provider_evidence=(("cann_ops_megamoe", "verified"),),
        ),
        opt=OptimizationSpec(
            quant="mxfp8",
            kv_cache_dtype="bf16",
            indexer_kv_dtype="bf16",
            graph_capture="full_decode_only",
            torch_compile=True,
            npugraph_ex=False,
            flashcomm1=False,
            fused_mc2=0,
            prefill_mc2=False,
            force_eplb=False,
            mlapo=False,
            multistream_shared_expert=True,
            sfa_dcp_sharded_indexer=False,
            moe_comm_mode="mc2",
            engram_cpu_offload=False,
            sparse_kv_offload=False,
            feature_track="shipping",
        ),
        speculation=SpeculationSpec(
            method="mtp",
            proposal_tokens=0,
            acceptance_length=1.0,
            draft_enforce_eager=False,
            recover_ssm=False,
        ),
        workload=WorkloadSpec(
            prompt_tokens=4096,
            output_tokens=256,
            concurrency=16,
            prefix_tokens=0,
            arrival_gap_ms=0.0,
            block_size=128,
            max_model_len=32768,
            max_num_seqs=128,
            max_num_batched_tokens=8192,
            chunked_prefill=True,
            async_scheduling=False,
            role="decode",
            ttft_slo_ms=1500.0,
            tpot_slo_ms=35.0,
            pd_kv_transfer="mooncake",
            prefix_cache=False,
        ),
        expert=ExpertOverrides(
            layers=4,
            language_model_only=False,
            collective_startup_mode="calibrated",
            matrix_compute_policy="native",
            hardware_derivation=(("clock_scale", "1.0"),),
            fabric_overrides=(("hccs_gbps", 392.0),),
            diffusion_options=(("cfg_branches", "2"), ("infer_steps", "20")),
        ),
        admission_tier="structural_probe",
        profiler_evidence=ProfilerEvidence(
            source_kind="msprof",
            no_forward_latency_leakage=True,
            schema_version="1",
            steps=(
                ProfilerStepEvidence(
                    step_id="s0",
                    phase="decode",
                    scope="model",
                    query_tokens=(1, 1),
                    context_tokens=(1024, 2048),
                    sequences=(
                        ProfilerSequenceEvidence(request_id="r0", prompt_tokens=1024, samples=False),
                        ProfilerSequenceEvidence(request_id="r1", prompt_tokens=2048, samples=UNSET),
                    ),
                    replica_assignment=(("r0", 0), ("r1", 1)),
                    media_tokens_per_sequence=0,
                    image_size=(720, 1280),
                ),
            ),
        ),
    )


def test_codec_spec_v1_json_yaml_roundtrip_and_tristate_preservation(tmp_path: Path) -> None:
    full = _full_spec()
    fmts: tuple[Literal["json", "yaml"], ...] = ("json", "yaml")
    for fmt in fmts:
        encoded = encode_spec(full, fmt=fmt)
        assert SPEC_SCHEMA_VERSION in encoded
        assert "$type" not in encoded
        assert "$slot" not in encoded
        assert "$tuple" not in encoded
        restored = decode_spec(encoded, fmt=fmt)
        assert restored == full
        assert restored.spec_digest == full.spec_digest

    json_file = write_spec(full, tmp_path / "scenario.json")
    yaml_file = write_spec(full, tmp_path / "scenario.yaml")
    assert read_spec(json_file) == full
    assert read_spec(yaml_file) == full

    # Strict tri-state preservation: UNSET (omitted) vs False vs 0.
    base = SimulationSpec(model="qwen3-32b", hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4))
    spec_false = base.with_opt(mlapo=False).with_parallel(sp=False)
    spec_zero = base.with_opt(fused_mc2=0).with_env(hccl_buffsize_mib=0, task_queue_level=0)

    base_doc = spec_to_dict(base)
    assert "opt" not in base_doc
    assert "parallel" not in base_doc
    assert "env" not in base_doc

    for variant in (base, spec_false, spec_zero):
        for fmt in fmts:
            rt = decode_spec(encode_spec(variant, fmt=fmt), fmt=fmt)
            assert rt == variant
            assert rt.spec_digest == variant.spec_digest

    rt_base = decode_spec(encode_spec(base, fmt="yaml"))
    rt_false = decode_spec(encode_spec(spec_false, fmt="yaml"))
    rt_zero = decode_spec(encode_spec(spec_zero, fmt="yaml"))
    assert rt_base.opt.mlapo is UNSET
    assert rt_base.opt.fused_mc2 is UNSET
    assert rt_false.opt.mlapo is False
    assert rt_false.parallel.sp is False
    assert rt_zero.opt.fused_mc2 == 0 and type(rt_zero.opt.fused_mc2) is int
    assert rt_zero.env.hccl_buffsize_mib == 0 and type(rt_zero.env.hccl_buffsize_mib) is int
    assert rt_zero.env.task_queue_level == 0 and type(rt_zero.env.task_queue_level) is int
    assert len({rt_base.spec_digest, rt_false.spec_digest, rt_zero.spec_digest}) == 3


def test_unregistered_selector_requires_a_real_model_definition() -> None:
    """A catalog miss must not guess an architecture from a similar model name."""
    spec = SimulationSpec(
        model="unregistered-vl-3b", hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=1),
        opt=OptimizationSpec(quant="bf16"), admission_tier="structural_probe",
    )
    with pytest.raises(SimDiagnosticError, match="model_catalog_unknown:unregistered-vl-3b") as missing:
        resolve_scenario(spec)
    assert missing.value.code == "SIM_RESOLVE_MODEL_UNKNOWN"
    source = Path(__file__).resolve().parents[3] / "mindie_agent/sim/_data/model_configs/qwen3-0.6b.json"
    config = json.loads(source.read_text(encoding="utf-8"))
    inline = resolve_scenario(spec.with_model_config(config))
    assert inline.model_spec.layers == config["num_hidden_layers"]
    assert inline.model_spec.hidden_size == config["hidden_size"]
    assert any(n.rule_id == "RESOLVE_INLINE_MODEL_CONFIG" for n in inline.receipt.normalizations)


def test_codec_spec_v1_diagnostic_errors() -> None:
    with pytest.raises(SimDiagnosticError) as retired_exc:
        decode_spec('{"schema": "sim.spec/1", "model": "qwen3-32b", "hardware": {"sku": "Ascend910_9362"}, "workload": {"tpot_ms": 40.0}}')
    assert retired_exc.value.code == "SIM_SPEC_RETIRED_FIELD_NAME"
    assert "workload.tpot_slo_ms" in retired_exc.value.suggested_fix

    with pytest.raises(SimDiagnosticError) as typo_exc:
        decode_spec('{"schema": "sim.spec/1", "model": "qwen3-32b", "hardware": {"sku": "Ascend910_9362"}, "opt": {"fused_mc": 2}}')
    assert typo_exc.value.code == "SIM_SPEC_UNKNOWN_FIELD"
    assert "opt.fused_mc2" in typo_exc.value.suggested_fix

    with pytest.raises(SimDiagnosticError) as schema_exc:
        decode_spec('{"schema": "sim.spec/99", "model": "qwen3-32b", "hardware": {"sku": "Ascend910_9362"}}')
    assert schema_exc.value.code == "SIM_CODEC_SCHEMA_MISMATCH"

    with pytest.raises(SimDiagnosticError) as bool_int_exc:
        decode_spec('{"schema": "sim.spec/1", "model": "qwen3-32b", "hardware": {"sku": "Ascend910_9362"}, "parallel": {"tp": true}}')
    assert bool_int_exc.value.code == "SIM_SPEC_INVALID_VALUE"

    with pytest.raises(SimDiagnosticError) as parse_exc:
        decode_spec("{not valid json", fmt="json")
    assert parse_exc.value.code == "SIM_CODEC_PARSE_ERROR"


def test_codec_receipt_v1_roundtrip_and_audit_integrity(tmp_path: Path) -> None:
    launch_spec, launch_receipt = from_launch(
        ["vllm", "serve", "qwen3-32b", "--tensor-parallel-size", "4", "--enforce-eager", "--mystery-opt", "x"],
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
    )
    scenario = resolve_scenario(launch_spec, launch_receipt=launch_receipt)
    receipt = scenario.receipt
    assert receipt.has_normalizations is True
    assert receipt.has_unconsumed_unknowns is True

    for fmt in ("json", "yaml"):
        encoded = encode_receipt(receipt, fmt=fmt)
        assert RECEIPT_SCHEMA_VERSION in encoded
        assert "$type" not in encoded
        restored = decode_receipt(encoded, fmt=fmt)
        assert restored == receipt

    rpath = write_receipt(receipt, tmp_path / "receipt.yaml")
    assert read_receipt(rpath) == receipt

    with pytest.raises(SimDiagnosticError) as bad_schema:
        decode_receipt('{"schema": "sim.receipt/9"}')
    assert bad_schema.value.code == "SIM_CODEC_SCHEMA_MISMATCH"


@pytest.mark.case_timeout(180)  # Real multi-step comparison and conservation replay.
def test_codec_comparison_v1_roundtrip_real_compare_and_conservation(tmp_path: Path) -> None:
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4),
        opt=OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        workload=WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
    )
    scenario = resolve_scenario(spec)
    step = resolve_step(scenario, DecodeRequest(bs=4, ctx=1024))
    pred = sim.predict(step)
    arm_eager = sim.intervene.config("eager_mode", {"opt.graph_capture": "eager"})
    arm_noop = sim.intervene.config("noop_mode", {"opt.graph_capture": "full_decode_only"})
    real_cmp = sim.compare(pred, target_reduction_pct=10, interventions=(arm_eager, arm_noop))

    for fmt in ("json", "yaml"):
        encoded = encode_comparison(real_cmp, fmt=fmt)
        assert COMPARISON_SCHEMA_VERSION in encoded
        assert "$type" not in encoded
        assert "$slot" not in encoded
        restored = decode_comparison(encoded, fmt=fmt)
        assert restored == real_cmp

    cpath = write_comparison(real_cmp, tmp_path / "comparison.json")
    assert read_comparison(cpath) == real_cmp

    # Rich counterfactual comparison with pruning_audit, incremental_matrix, and recommended_npu_experiments.
    baseline_step = ComparedStep(
        name="baseline",
        physical_plan_sha256="a" * 64,
        origin_receipt_sha256="b" * 64,
        table_sha256="c" * 64,
        effective_table_sha256="d" * 64,
        table_sku="Ascend910_9362",
        calibrated=18,
        primitives=20,
        span_ns=1_000_000,
        fixed_work_lower_ns=700_000,
        practical_lower_ns=850_000,
        critical_path_ns=850_000,
        gaps=GapBreakdown(capacity_ns=50_000, dependency_ns=100_000, contention_ns=50_000, wait_ns=100_000),
        by_resource_ns=((Bottleneck.CUBE, 600_000), (Bottleneck.HBM_SHARED, 400_000)),
        hotspots=(),
        unattributed_ns=1_000_000,
        captures=(("aclgraph_full", 10),),
        streams=((0, 10),),
        mc2_modes=((0, 10),),
        changed_occurrences=0,
    )
    exp = MinimalNpuExperiment(
        arm_id="arm_a",
        objective="Verify w8a8 decode speedup",
        command_hint="vllm serve qwen3-32b --quantization w8a8",
        required_devices=4,
        unverified_assumptions=("kernel fusion parity",),
        expected_metric_delta="-12%",
    )
    gain_a = IncrementalGainBreakdown(baseline_ns=1_000_000, arm_ns=880_000, independent_delta_ns=120_000)
    gain_ab = IncrementalGainBreakdown(
        baseline_ns=1_000_000, arm_ns=820_000, independent_delta_ns=120_000,
        combined_delta_ns=180_000, conditional_incremental_delta_ns=60_000, base_arm_id="arm_a",
    )
    rich_cmp = ModelingComparison(
        baseline=baseline_step,
        target_ns=900_000,
        screens=(),
        trials=(),
        counterfactual_arms=(
            CounterfactualArmRecord(
                arm_id="arm_a", layer="config", status="evaluated", gain=gain_a,
                spec_digest="e" * 64, resolved_digest="f" * 64, realized_execution_sha256="1" * 64,
                minimal_npu_experiment=exp, admission_tier=COUNTERFACTUAL_ADMISSION_TIER,
            ),
            CounterfactualArmRecord(
                arm_id="arm_pruned", layer="logical_graph", status="hard_pruned",
                pruning_kind="hard_physical_bound", pruning_reason="L_hard > T*",
                hard_lower_bound_ns=950_000, admission_tier=COUNTERFACTUAL_ADMISSION_TIER,
            ),
        ),
        pruning_audit=(
            PruningAuditEntry(
                arm_id="arm_pruned", pruning_kind="hard_physical_bound",
                target_ns=900_000, lower_bound_ns=950_000, evidence_ref="farkas", reason="L_hard > T*",
            ),
        ),
        incremental_matrix=(
            IncrementalMatrixEntry(
                base_arm_id="arm_a", added_arm_id="arm_b", combined_arm_id="arm_ab",
                breakdown=gain_ab, added_independent_delta_ns=50_000, synergy_delta_ns=10_000,
            ),
        ),
        recommended_npu_experiments=(exp,),
        table_sha256="c" * 64,
        effective_table_sha256="d" * 64,
    )
    assert decode_comparison(encode_comparison(rich_cmp, fmt="yaml"), fmt="yaml") == rich_cmp

    # Conservation tamper must fail closed.
    raw_cmp_json = encode_comparison(rich_cmp, fmt="json")
    tampered_json = raw_cmp_json.replace(f'"span_ns": {rich_cmp.baseline.span_ns}', '"span_ns": 999999', 1)
    assert tampered_json != raw_cmp_json
    with pytest.raises(SimDiagnosticError) as inv_exc:
        decode_comparison(tampered_json)
    assert inv_exc.value.code == "SIM_CODEC_INVARIANT_VIOLATION"


def test_codec_physical_plan_v2_seal_replay_and_tamper_guards(tmp_path: Path) -> None:
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4),
        opt=OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        workload=WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
    )
    step = resolve_step(resolve_scenario(spec), DecodeRequest(bs=4, ctx=1024))
    compiled = sim.compile_step(step)
    plan = compiled.physical_plan
    assert plan is not None

    sealed_bytes = encode_physical_plan(plan)
    header = inspect_physical_plan_header(sealed_bytes)
    assert header["schema"] == PHYSICAL_PLAN_SCHEMA_VERSION
    assert header["physical_plan_sha256"] == plan.physical_plan_sha256
    assert header["canonical_sha256"] == canonical_sha256(plan)
    assert header["canonical_sku"] == "Ascend910_9362"
    assert isinstance(header["kernel_count"], int) and header["kernel_count"] > 0

    plan_path = write_physical_plan(plan, tmp_path / "sealed.plan.json")
    restored = read_physical_plan(plan_path, validate_abis=True)
    assert restored == plan
    assert restored.physical_plan_sha256 == plan.physical_plan_sha256
    assert canonical_sha256(restored) == canonical_sha256(plan)

    # Standalone case-free replay matches original bit-for-bit.
    receipt_orig = evaluate_physical_plan(plan)
    receipt_restored = evaluate_physical_plan(restored)
    assert receipt_restored.summary.step_span_ns == receipt_orig.summary.step_span_ns
    assert receipt_restored.receipt_sha256 == receipt_orig.receipt_sha256

    # Tampered payload digest rejected before decompression.
    orig_payload_sha = header["payload_sha256"]
    assert isinstance(orig_payload_sha, str)
    tampered_sealed = sealed_bytes.decode("ascii").replace(orig_payload_sha, "0" * 64, 1)
    with pytest.raises(SimDiagnosticError) as digest_exc:
        decode_physical_plan(tampered_sealed)
    assert digest_exc.value.code == "SIM_CODEC_DIGEST_MISMATCH"

    # Unallowlisted pickle class rejected by restricted unpickler.
    class _HostilePayload:
        def __reduce__(self) -> tuple[object, tuple[str]]:
            return (os.system, ("echo forbidden",))

    hostile_comp = zlib.compress(pickle.dumps(_HostilePayload(), protocol=5))
    hostile_env: dict[str, object] = {
        **header,
        "payload_b64": base64.b64encode(hostile_comp).decode("ascii"),
        "payload_sha256": hashlib.sha256(hostile_comp).hexdigest(),
    }
    with pytest.raises(SimDiagnosticError) as unsafe_exc:
        decode_physical_plan(json.dumps(hostile_env))
    assert unsafe_exc.value.code == "SIM_CODEC_UNSAFE_PAYLOAD"


_SHIPPING_FAIL_CLOSED_CATALOG_MODELS: dict[str, tuple[str, dict[str, object]]] = {
    "kimi-k3-dspark": ("model_standalone_draft_unsupported", {"env": RuntimeEnv(stack="ideal_target")}),
    "kimi-k3-dspark-block5": ("model_standalone_draft_unsupported", {"env": RuntimeEnv(stack="ideal_target")}),
    "kimi-k2-thinking": ("model_effective_quant_unsupported:w4a16", {"opt": OptimizationSpec(quant="w8a8_dynamic")}),
    "kimi-k2.5": ("model_effective_quant_unsupported:w4a16", {"opt": OptimizationSpec(quant="w8a8_dynamic")}),
    "kimi-k2.6": ("model_effective_quant_unsupported:w4a16", {"opt": OptimizationSpec(quant="w8a8_dynamic")}),
    "qwen3-vl-8b": ("model_coverage_incomplete:partial:qwen3-vl-8b", {"env": RuntimeEnv(stack="ideal_target")}),
    "kimi-linear-48b-a3b": (
        "kda_mixed_projection_requires_integral_equal_heads_and_full_rank_bf16_gate",
        {"env": RuntimeEnv(stack="ideal_target")},
    ),
    "bailing-v3": ("model_shipping_architecture_unmerged:bailing_v3", {"env": RuntimeEnv(stack="ideal_target")}),
}


@pytest.mark.parametrize("model_key", BUILTIN_MODEL_KEYS)
def test_all_64_catalog_models_resolve_memory_and_step_cleanly(model_key: str) -> None:
    assert len(BUILTIN_MODEL_KEYS) >= 56
    assert set(CATALOG_MODEL_KEYS) <= set(BUILTIN_MODEL_KEYS)
    spec = SimulationSpec(
        model=model_key,
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=1),
        parallel=ParallelSpec(tp=1),
    )
    if model_key in _SHIPPING_FAIL_CLOSED_CATALOG_MODELS:
        expected_err, opt_in = _SHIPPING_FAIL_CLOSED_CATALOG_MODELS[model_key]
        with pytest.raises(ModelingError, match=expected_err):
            resolve_scenario(spec)
        spec = SimulationSpec(
            model=model_key,
            hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=1),
            parallel=ParallelSpec(tp=1),
            **opt_in,  # type: ignore[arg-type]
        )
    scenario = resolve_scenario(spec)
    mem = compute_resident_memory(scenario)
    assert scenario.weight_layout.total_body_params > 0
    assert mem.weights_bytes > 0
    assert len(scenario.table_sha256) == 64
    assert len(scenario.effective_table_sha256) == 64
    assert len(scenario.spec_digest) == 64
    assert len(scenario.resolved_digest) == 64

    if scenario.model_traits.is_diffusion:
        assert scenario.serving.deployment_role == "diffusion"
        assert scenario.capacity.kv_bytes_per_token_per_rank == 0
        assert mem.max_kv_blocks_per_rank == 0
        s0 = resolve_step(scenario, DenoiseRequest(bs=1, latent_tokens=1024, step_index=0, total_steps=20, cfg_scale_factor=2))
        s1 = resolve_step(scenario, DenoiseRequest(bs=2, latent_tokens=2048, step_index=5, total_steps=20, cfg_scale_factor=2))
        assert s0.scenario is scenario and s1.scenario is scenario
        assert s0.resolved_digest != s1.resolved_digest
        assert "dit_denoise_step" in s0.active_mechanisms
    else:
        st_dec1 = resolve_step(scenario, DecodeRequest(bs=1, ctx=512))
        st_dec2 = resolve_step(scenario, DecodeRequest(bs=8, ctx=4096))
        st_pre = resolve_step(scenario, PrefillRequest(bs=2, prompt_len=1024, prefix_len=128))
        st_ver = resolve_step(scenario, VerifyRequest(bs=4, ctx=2048, proposal_tokens=2))
        assert st_dec1.scenario is scenario
        assert st_dec2.scenario is scenario
        assert st_pre.scenario is scenario
        assert st_ver.scenario is scenario
        assert len({st_dec1.resolved_digest, st_dec2.resolved_digest, st_pre.resolved_digest, st_ver.resolved_digest}) == 4


@pytest.mark.parametrize(
    ("quant_name", "expected_bpe", "expected_expert_bpe"),
    [
        ("bf16", 2.0, 2.0),
        ("fp16", 2.0, 2.0),
        ("w8a8", 1.0, 1.0),
        ("w8a8_dynamic", 1.0, 1.0),
        ("w4a8", 0.5, 0.5),
        ("w4a8_dynamic", 0.5, 0.5),
        ("mxfp4", 0.5, 0.5),
        ("mxfp8", 1.0, 1.0),
        ("fp8", 1.0, 1.0),
        ("mxfp8_mxfp4", 1.0, 0.5),
        ("W8A8_MXFP8+W4A8_MXFP", 1.0, 0.5),
        ("w8a8_mxfp8", 1.0, 1.0),
        ("w4a8_mxfp", 1.0, 0.5),
        ("w4a8_mxfp4", 1.0, 0.5),
        ("w4a4_mxfp4", 0.5, 0.5),
        ("mxfp4_routed_only", 2.0, 0.5),
    ],
)
def test_all_quant_protocols_weight_precision(
    quant_name: str, expected_bpe: float, expected_expert_bpe: float,
) -> None:
    spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=16),
        parallel=ParallelSpec(tp=8, dp=2, ep=16),
        opt=OptimizationSpec(quant=quant_name),
    )
    sc = resolve_scenario(spec)
    assert sc.quant.weight_bytes_per_elem == expected_bpe
    assert sc.quant.expert_weight_bytes_per_elem == expected_expert_bpe
    if quant_name == "W8A8_MXFP8+W4A8_MXFP":
        assert sc.quant.quant_method == "w4a8_mxfp"
        assert (sc.quant.weight_dtype, sc.quant.expert_weight_dtype) == ("fp8_e4m3", "mxfp4")
        assert any(n.rule_id == "QUANT_RECIPE_ALIAS" for n in sc.receipt.normalizations)
    assert sc.weight_layout.per_rank_weight_bytes > 0


@pytest.mark.parametrize(
    ("role_in", "expected_role"),
    [
        ("prefill", "pd_prefill"),
        ("pd_prefill", "pd_prefill"),
        ("decode", "pd_decode"),
        ("pd_decode", "pd_decode"),
        ("unified", "colocated"),
        ("colocated", "colocated"),
        ("pd_disaggregated", "pd_disaggregated"),
    ],
)
def test_pd_roles_slos_and_diffusion_options_resolution(role_in: str, expected_role: str) -> None:
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4),
        workload=WorkloadSpec(
            role=role_in,  # type: ignore[arg-type]
            prompt_tokens=2048,
            output_tokens=512,
            concurrency=16,
            ttft_slo_ms=800.0,
            tpot_slo_ms=30.0,
            pd_kv_transfer="mooncake",
        ),
    )
    sc = resolve_scenario(spec)
    assert sc.serving.deployment_role == expected_role
    assert sc.serving.ttft_slo_ms == 800.0
    assert sc.serving.tpot_slo_ms == 30.0
    assert sc.serving.pd_kv_transfer == "mooncake"
    mem = compute_resident_memory(sc)
    assert mem.kv_cache_required_bytes > 0

    dit_spec = SimulationSpec(
        model="hunyuan-video-dit",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4),
        expert=ExpertOverrides(
            diffusion_options=(
                ("infer_steps", "25"),
                ("cfg_branches", "2"),
                ("cfg_parallel", "2"),
                ("dit_cache_method", "teacache"),
                ("sparse_attention_op", "radial"),
            ),
        ),
        admission_tier="structural_probe",
    )
    dit_sc = resolve_scenario(dit_spec)
    assert dit_sc.diffusion.is_diffusion is True
    assert dit_sc.diffusion.infer_steps == 25
    assert dit_sc.diffusion.cfg_branches == 2
    assert dit_sc.diffusion.cfg_parallel == 2
    assert dit_sc.diffusion.dit_cache_method == "teacache"
    assert dit_sc.diffusion.sparse_attention_op == "radial"
    dit_step = resolve_step(dit_sc, DenoiseRequest(bs=1, latent_tokens=4096, step_index=0, total_steps=25, cfg_scale_factor=2))
    assert "dit_cache:teacache" in dit_step.active_mechanisms
    assert "dit_sparse_attn:radial" in dit_step.active_mechanisms
