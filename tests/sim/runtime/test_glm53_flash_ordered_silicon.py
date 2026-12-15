# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise GLM-5.3-Flash ordered silicon oracle invariants and release-track isolation."""

from pathlib import Path

import pytest
from _support.clean_step import compose_clean_case as compose_case
from _support.clean_step import evaluate_clean_step as evaluate_step
from mindie_agent.contracts.cann_abi import cann_version_in_window, parse_cann_version
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.agent import predict
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
)
from scripts.dev.audit_stage_e_launch_parity import plan_launches
from scripts.dev.glm53_flash_ordered_oracle import (
    _NEGATIVE_INPUTS,
    _ORACLE,
    _positive_input,
    _stack,
    bind_capture_runtime,
    evaluate_entry,
    load_oracle,
)


def test_glm53_negative_guards_fail_closed_with_expected_diagnostics() -> None:
    for coupling_id, (_, expected_diag) in _NEGATIVE_INPUTS.items():
        record = evaluate_entry({
            "tier": "NGP",
            "pool_entry_id": f"unit-{coupling_id}",
            "case_id": f"unit-{coupling_id}",
            "hw_sku": "Ascend910_9362",
            "image_track": "track_b_nightly_main_a3",
            "vllm_ascend_git_sha": None,
            "model_key": None,
            "coupling_id": coupling_id,
            "capture_meta": None,
        })
        assert record["status"] == "NGP_REJECTED", record
        assert record["passed"] is True
        assert expected_diag in record.get("exception", "")


def test_glm53_stack_pin_isolates_rc1_and_nightly() -> None:
    rc1_pin, rc1_label = _stack(
        {
            "tier": "TS",
            "image_track": "track_a_v0340rc1_a5",
            "vllm_ascend_git_sha": "f76408ca" + "0" * 32,
        },
        {"cann_version": "9.3.0.P257"},
    )
    nightly_pin, nightly_label = _stack(
        {
            "tier": "TS",
            "image_track": "track_b_nightly_main_a5",
            "vllm_ascend_git_sha": "a28bbccfd" + "0" * 31,
        },
        {"cann_version": "9.3.0.P253"},
    )
    assert rc1_pin == StackReleasePin.ASCEND_V0340RC1
    assert rc1_label == "RC1"
    assert nightly_pin == StackReleasePin.ASCEND_NIGHTLY
    assert nightly_label == "NIGHTLY"


def test_glm53_native_plan_expands_ordered_launches_on_both_tracks() -> None:
    for pin in (StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY):
        spec = SimulationSpec(
            model="glm-5.3-flash",
            hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
            parallel=ParallelSpec(tp=2, ep=2),
            opt=OptimizationSpec(quant="w8a8_mxfp8", kv_cache_dtype="bf16"),
            expert=ExpertOverrides(layers=4),
            admission_tier="structural_probe",
        )
        spec = bind_capture_runtime(spec, {"serve_argv": ["vllm", "serve"]}, pin)
        scenario = resolve_scenario(spec)
        result = predict(resolve_step(scenario, DecodeRequest(bs=2, ctx=512)))
        assert result.physical_plan is not None and result.evaluated_origin is not None
        launches = plan_launches(result.physical_plan, result.evaluated_origin, 0)
        assert launches
        assert any(launch.symbol == "HcPre" for launch in launches)
        assert spec.env.stack_pin == pin.value


@pytest.mark.skipif(not _ORACLE.is_file(), reason="requires the sealed GLM-5.3-Flash U133 archive")
def test_sealed_glm53_oracle_preserves_tracks_and_mtp_boundaries() -> None:
    entries = load_oracle(Path(_ORACLE))
    assert len(entries) == 159
    tracks = {entry["image_track"] for entry in entries}
    assert tracks == {
        "track_a_v0340rc1_a3",
        "track_a_v0340rc1_a5",
        "track_b_nightly_main_a3",
        "track_b_nightly_main_a5",
    }
    mtp_entries = [entry for entry in entries if entry["tier"] != "NGP" and entry["trace"].get("draft_substeps_in_step", 0) > 0]
    assert len(mtp_entries) == 61
    for entry in mtp_entries[:5]:
        meta = entry["capture_meta"]
        assert meta is not None
        pin, _ = _stack(entry, meta)
        _, _, options, _, _ = _positive_input(entry, meta, pin, {})
        assert options["layers"] == entry["verified_layer_count"]
        assert entry["trace"]["target_row_end"] < len(entry["trace"]["occurrences"])


def test_cann_build_patch_ordering_and_window_semantics() -> None:
    p253 = parse_cann_version("9.3.0.P253")
    p257 = parse_cann_version("9.3.0.P257")
    base = parse_cann_version("9.3.0")
    assert p253.build_patch == 253
    assert p257.build_patch == 257
    assert base.build_patch is None
    assert base < p253 < p257
    assert cann_version_in_window("9.3.0.P253", "9.3.0", "9.3.0")
    assert cann_version_in_window("9.3.0.P257", "9.3.0.P253", "9.3.0.P257")
    assert not cann_version_in_window("9.3.0.P253", "9.3.0.P257", "9.3.0.P257")
    assert "build_patch" in base.canonical_fields(lambda x: x)


def test_glm53_int8_kpool_pd_shared_expert_tp_and_mtp_zero_mhc() -> None:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    pd_case = compose_case(
        "glm-5.3-flash",
        "Ascend950DT_9582",
        options={
            "layers": 4,
            "tp": 1,
            "dp": 2,
            "ep": 2,
            "role": "pd_decode",
            "quant": "w8a8_mxfp8",
            "kv_cache_dtype": "int8",
            "indexer_kv_dtype": "int8",
            "stack_version": StackReleasePin.ASCEND_V0340RC1.value,
            "graph_capture_mode": "decode_only_graph_capture",
            "max_num_seqs": 16,
            "max_num_batched_tokens": 2048,
            "concurrency": 8,
            "prompt_tokens": 256,
            "output_tokens": 8,
            "scoped_tp_config": {
                "qkv_iproj_tensor_parallel_size": 2,
                "oproj_tensor_parallel_size": 2,
                "mlp_tensor_parallel_size": 2,
                "lmhead_tensor_parallel_size": 2,
                "embedding_tensor_parallel_size": 2,
                "shared_expert_tensor_parallel_size": 2,
            },
            "admission_mode": mode,
        },
    )
    assert pd_case.runtime.stack_version == StackReleasePin.ASCEND_V0340RC1.value
    pd_ev = evaluate_step(
        pd_case,
        StepRequest(phase="decode", tokens=1, context=512, sequences=2, scope="model", admission_mode=mode),
    )
    assert isinstance(pd_ev, OriginStepEvaluation)
    pd_symbols = [launch.symbol for launch in plan_launches(pd_ev.physical_plan, pd_ev.evaluated_origin, 0)]
    assert "PoolKeyIndexer" in pd_symbols
    assert "aclnnPoolKeyIndexer" not in pd_symbols

    mtp_case = compose_case(
        "glm-5.3-flash",
        "Ascend950DT_9582",
        options={
            "layers": 4,
            "tp": 2,
            "ep": 2,
            "quant": "w8a8_mxfp8",
            "kv_cache_dtype": "bf16",
            "spec_method": "mtp",
            "mtp_proposal_tokens": 3,
            "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
            "admission_mode": mode,
        },
    )
    assert mtp_case.runtime.stack_version == StackReleasePin.ASCEND_NIGHTLY.value
    mtp_ev = evaluate_step(
        mtp_case,
        StepRequest(phase="decode", tokens=4, context=512, sequences=2, scope="model", admission_mode=mode),
    )
    assert isinstance(mtp_ev, OriginStepEvaluation)
    mtp_symbols = [launch.symbol for launch in plan_launches(mtp_ev.physical_plan, mtp_ev.evaluated_origin, 0)]
    assert "_hc_split_sinkhorn_triton_kernel" not in mtp_symbols


def test_glm53_a5_nope_bf16_kda_writeback_and_replicated_sp_dense_mlp() -> None:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = compose_case(
        "glm-5.3-flash",
        "Ascend950DT_9582",
        options={
            "layers": 8,
            "tp": 2,
            "ep": 2,
            "sp": True,
            "enable_flashcomm1": True,
            "quant": "w8a8_mxfp8",
            "kv_cache_dtype": "bf16",
            "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
            "admission_mode": mode,
        },
    )
    ev = evaluate_step(
        case,
        StepRequest(phase="decode", tokens=1, context=512, sequences=4, scope="model", admission_mode=mode),
    )
    assert isinstance(ev, OriginStepEvaluation)
    symbols = [launch.symbol for launch in plan_launches(ev.physical_plan, ev.evaluated_origin, 0)]
    assert "MaskedFill" in symbols[:4]
    assert "_write_output" in symbols
    assert "_write_keypool_caches_kernel" in symbols
    assert "ScatterNdUpdate" in symbols
    assert "SparseFlashMlaMetadata" in symbols
    assert "SparseFlashMla" in symbols
    assert "GatherV2" in symbols
    assert "DynamicMxQuant" in symbols
    for forbidden in (
        "AllGatherMatmul",
        "MatmulReduceScatter",
        "ScatterPaKvCache",
        "SparseFlashAttention",
        "FusedInferAttentionScore",
        "aclnnIndexSelect",
    ):
        assert forbidden not in symbols, f"unexpected phantom launch {forbidden}"
    assert not any(
        "beta" in kernel.occurrence_key[-1] and "Sigmoid" in kernel.abi_binding.device_kernel_expansion
        for kernel in ev.physical_plan.kernels_by_rank[0][1]
    )


def test_glm53_a3_nope_bf16_and_c8kv_pcp2_launch_contract() -> None:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    bf16_case = compose_case(
        "glm-5.3-flash",
        "Ascend910_9362",
        options={
            "layers": 4,
            "tp": 2,
            "ep": 2,
            "quant": "w8a8",
            "kv_cache_dtype": "bf16",
            "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
            "admission_mode": mode,
        },
    )
    bf16_ev = evaluate_step(
        bf16_case,
        StepRequest(phase="decode", tokens=1, context=512, sequences=2, scope="model", admission_mode=mode),
    )
    assert isinstance(bf16_ev, OriginStepEvaluation)
    bf16_symbols = [launch.symbol for launch in plan_launches(bf16_ev.physical_plan, bf16_ev.evaluated_origin, 0)]
    assert "GatherV3" in bf16_symbols
    assert "ScatterNdUpdate" in bf16_symbols
    assert "SparseFlashAttentionVllm" in bf16_symbols
    assert "_write_output" in bf16_symbols
    assert "_write_keypool_caches_kernel" in bf16_symbols
    assert "Sigmoid" not in bf16_symbols
    assert "aclnnIndexSelect" not in bf16_symbols

    c8_pcp_case = compose_case(
        "glm-5.3-flash",
        "Ascend910_9362",
        options={
            "layers": 4,
            "tp": 2,
            "pcp": 2,
            "ep": 4,
            "sp": True,
            "enable_flashcomm1": True,
            "quant": "w8a8",
            "kv_cache_dtype": "int8",
            "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
            "admission_mode": mode,
        },
    )
    c8_ev = evaluate_step(
        c8_pcp_case,
        StepRequest(phase="decode", tokens=1, context=512, sequences=4, scope="model", admission_mode=mode),
    )
    assert isinstance(c8_ev, OriginStepEvaluation)
    c8_symbols = [launch.symbol for launch in plan_launches(c8_ev.physical_plan, c8_ev.evaluated_origin, 0)]
    assert "DynamicBlockQuant" in c8_symbols
    assert "ConcatD" in c8_symbols
    assert "ScatterNdUpdateSk" in c8_symbols
    assert "KvQuantSparseFlashAttentionVllm" in c8_symbols
    assert "KvCompressEpilog" not in c8_symbols


def test_glm53_clamped_swiglu_a3_fusions_a5_9kernel_megamoe3_and_reducemean() -> None:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    a3_case = compose_case(
        "glm-5.3-flash",
        "Ascend910_9382",
        options={
            "layers": 4,
            "tp": 4,
            "ep": 4,
            "quant": "w8a8",
            "kv_cache_dtype": "bf16",
            "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
            "admission_mode": mode,
        },
    )
    a3_ev = evaluate_step(
        a3_case,
        StepRequest(phase="decode", tokens=1, context=512, sequences=4, scope="model", admission_mode=mode),
    )
    assert isinstance(a3_ev, OriginStepEvaluation)
    a3_symbols = [launch.symbol for launch in plan_launches(a3_ev.physical_plan, a3_ev.evaluated_origin, 0)]
    assert "GroupedMatmulSwigluQuant" in a3_symbols
    assert "DequantSwigluQuant" in a3_symbols
    assert "ClippedSwiglu" in a3_symbols  # A3 dense MLP layers 0-2 keep aclnnClippedSwiglu
    assert "ReduceMean" in a3_symbols
    assert "aclnnMean" not in a3_symbols

    a5_case = compose_case(
        "glm-5.3-flash",
        "Ascend950DT_9582",
        options={
            "layers": 4,
            "tp": 2,
            "ep": 2,
            "sp": True,
            "enable_flashcomm1": True,
            "quant": "w8a8_mxfp8",
            "kv_cache_dtype": "bf16",
            "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
            "admission_mode": mode,
        },
    )
    a5_ev = evaluate_step(
        a5_case,
        StepRequest(phase="decode", tokens=1, context=512, sequences=4, scope="model", admission_mode=mode),
    )
    assert isinstance(a5_ev, OriginStepEvaluation)
    a5_symbols = [launch.symbol for launch in plan_launches(a5_ev.physical_plan, a5_ev.evaluated_origin, 0)]
    for expected in ("Slice", "ClipByValueV2", "Muls", "Sigmoid", "Mul", "Add", "ReduceMean"):
        assert expected in a5_symbols
    assert "ClippedSwiglu" not in a5_symbols
    assert "aclnnMean" not in a5_symbols

    mega_case = compose_case(
        "glm-5.3-flash",
        "Ascend950DT_9582",
        options={
            "layers": 4,
            "tp": 2,
            "dp": 2,
            "ep": 4,
            "sp": True,
            "enable_flashcomm1": True,
            "enable_fused_mc2": 3,
            "enable_shared_expert_dp": True,
            "enable_npugraph_ex": True,
            "quant": "w8a8_mxfp8",
            "kv_cache_dtype": "bf16",
            "stack_version": StackReleasePin.ASCEND_V0340RC1.value,
            "admission_mode": mode,
        },
    )
    mega_ev = evaluate_step(
        mega_case,
        StepRequest(phase="decode", tokens=1, context=512, sequences=4, scope="model", admission_mode=mode),
    )
    assert isinstance(mega_ev, OriginStepEvaluation)
    mega_symbols = [launch.symbol for launch in plan_launches(mega_ev.physical_plan, mega_ev.evaluated_origin, 0)]
    assert "MegaMoe" in mega_symbols
    assert "MoeDistributeDispatchV3" not in mega_symbols
    assert "ClippedSwiglu" not in mega_symbols
