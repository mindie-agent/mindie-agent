# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pin the runtime contracts exercised by the Wave 5D2-C2 typing changes."""

from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pytest
from mindie_agent.contracts import codec, wire
from mindie_agent.contracts.abi_derivation import CaptureContext, derive_captured_abi_invocation
from mindie_agent.contracts.abi_registry.cann_attention_mla import TEMPLATES
from mindie_agent.contracts.ascend_identity import ascend_sku_aliases
from mindie_agent.contracts.ascend_smi import (
    SmiTopologyRow,
    parse_npu_smi_info,
    parse_npu_smi_topology,
)
from mindie_agent.contracts.calibration_custody import (
    canonical_bundle_sha256,
    read_archived_calibration_manifest,
    verify_calibration_bundle,
)
from mindie_agent.contracts.cann_abi import (
    cann_version_in_window,
    extract_cann_version_from_text,
    parse_cann_version,
)
from mindie_agent.contracts.cann_op_taxonomy import classify_cann_op
from mindie_agent.contracts.digest import canonical_sha256, parse_sha256sums
from mindie_agent.contracts.errors import CodecError
from mindie_agent.contracts.ir.calibration import (
    CalibrationOverlay,
    CalibrationRecord,
    CalibrationScope,
    CalibrationSplit,
)
from mindie_agent.contracts.ir.capability import (
    ResolvedCaptureDomainBinding,
    ResolvedDeploymentBinding,
)
from mindie_agent.contracts.ir.hardware import ChipArch
from mindie_agent.contracts.ir.model import AttentionSpec, LayerPatternSpec
from mindie_agent.contracts.ir.spine import (
    DType,
    LinearShardingPlan,
    LinearShardingRole,
    PrecisionSpec,
)
from mindie_agent.contracts.ir.types import AttentionKind, FfnKind, KvTransferProtocol
from mindie_agent.contracts.reconciliation import (
    classify_observed_kernel_signature,
    grade_law5_summary,
)
from mindie_agent.contracts.sim_screen import decode_sim_screen

pytestmark = pytest.mark.tier0


def test_wire_canonicalizes_legacy_supply_and_retains_rate_token() -> None:
    supply = wire.read_measured_supply(
        b'{"schema":"measured-supply/1","rate_flops_per_s":"42","status":"unknown"}'
    )
    assert supply.rate_flops_per_s == 42.0
    assert wire.write_measured_supply(supply) == (
        b'{"rate_flops_per_s":"42","schema_version":"mindie-profiler-measured-supply/1",'
        b'"status":"unknown"}'
    )
    with pytest.raises(CodecError, match="ambiguous_public_schema"):
        wire.read_measured_supply(
            b'{"schema":"measured-supply/1","schema_version":"mindie-profiler-measured-supply/1"}'
        )
    with pytest.raises(CodecError) as rejected:
        wire.read_model_structure(
            b'{"schema_version":"mindie-model-structure/1","model":"test","nodes":[{"predicted_us":1}]}'
        )
    assert (rejected.value.path, rejected.value.code) == (
        "$.nodes[0].predicted_us",
        "blind_prediction_field",
    )


def test_capture_preserves_physical_shapes_empty_slots_and_list_attributes() -> None:
    context = CaptureContext.from_model_config({"num_attention_heads": 8, "hidden_size": 512})
    assert context.head_dim == 64
    invocation = derive_captured_abi_invocation(
        op_type="UnregisteredParityOp",
        input_shapes=[
            {"shape": [2, 3], "physical_shape": [2, 4], "dtype": "DT_FLOAT16", "layout": "ND"},
            None,
            [],
        ],
        input_dtypes=[None, None, "DT_INT64"],
        explicit_attrs={"axes": [0, 2], "rejected": {"invalid": 1}},
        context=context,
    )
    payload = invocation.to_compact_dict()
    tensor, null, scalar = invocation.inputs
    assert (tensor.shape, tensor.physical_shape, tensor.dtype) == ((2, 3), (2, 4), "fp16")
    assert (null.state, scalar.state, scalar.shape) == ("null", "scalar", ())
    assert invocation.status == "unknown_abi"
    assert invocation.attr_map()["axes"].value == (0, 2)
    assert invocation.notes == (
        "rejected_attr_rejected:attr 'rejected' expects str, got {'invalid': 1}",
    )
    assert payload["attrs"] == [
        {
            "name": "axes",
            "value": [0, 2],
            "value_kind": "int_array",
            "required": False,
            "provenance": "observed",
            "derivation_rule": "explicit_captured_attr",
        }
    ]
    assert (
        payload["signature_digest"]
        == "57030cf6984da4060e0b15064a500f06af3c785a622c40f4573eeeeba2c219dc"
    )


def test_attention_registry_keeps_extended_slots_and_attribute_order() -> None:
    templates = {template.abi_id: template for template in TEMPLATES}
    v2 = templates["aclnnFusedInferAttentionScoreV2"]
    for version, extras in (
        ("V3", ("query_rope", "key_rope", "key_rope_antiquant_scale")),
        (
            "V4",
            (
                "query_rope",
                "key_rope",
                "key_rope_antiquant_scale",
                "dequant_scale_query",
                "learnable_sink",
            ),
        ),
    ):
        newer = templates[f"aclnnFusedInferAttentionScore{version}"]
        assert newer.inputs[: len(v2.inputs)] == v2.inputs
        assert tuple(slot.name for slot in newer.inputs[len(v2.inputs) :]) == extras
    prolog_v3 = templates["aclnnMlaPrologV3WeightNz"]
    prolog_v4 = templates["aclnnMlaPrologV4WeightNz"]
    assert prolog_v4.attrs[:-1] == prolog_v3.attrs
    assert (prolog_v4.attrs[-1].name, prolog_v4.attrs[-1].value_kind) == ("do_rope", "bool")


def test_custody_retains_archived_bytes_and_canonical_checksum(tmp_path: Path) -> None:
    body = {
        "schema": "mindie-calibration-bundle/1",
        "target_stack": {"sku": "Ascend910B4"},
        "artifacts": [],
    }
    checksum = sha256(
        b'{"artifacts":[],"schema":"mindie-calibration-bundle/1","target_stack":{"sku":"Ascend910B4"}}'
    ).hexdigest()
    doc = {**body, "bundle_sha256": checksum}
    assert canonical_bundle_sha256(doc) == canonical_sha256(body) == checksum
    archived = tmp_path / "manifest.json"
    raw = b"  " + codec.canonical_bytes(doc) + b"\n"
    archived.write_bytes(raw)
    assert read_archived_calibration_manifest(archived) == raw
    custody = verify_calibration_bundle(archived)
    assert (custody.bundle_sha256, custody.soc_arch, custody.verified_members) == (
        checksum,
        "A2",
        (),
    )
    assert parse_sha256sums(f"\ufeff# seal\n{checksum.upper()} *manifest.json\n") == {
        "manifest.json": checksum
    }

    archived.write_bytes(raw.replace(b'"artifacts":[]', b'"artifacts":[],"artifacts":[]'))
    with pytest.raises(ValueError, match="calibration_bundle_duplicate_json_key:artifacts"):
        verify_calibration_bundle(archived)


def test_cann_window_and_ascend_topology_keep_release_and_id_semantics() -> None:
    release = extract_cann_version_from_text("runtime=[9.0.0.2:26.2.rc1]")
    assert release == "26.2.rc1"
    parsed = parse_cann_version(release)
    assert parse_cann_version(version=release) is parse_cann_version(version=release)
    assert cann_version_in_window(parsed, min_cann_version="26.2.rc1", max_cann_version="26.2.0")
    assert not cann_version_in_window(parsed, min_cann_version="26.2.0")

    assert ascend_sku_aliases("800I-A3-8P") == (
        "a3",
        "910c",
        "800i-a3",
        "a3-8p",
        "800i-a3-16p",
        "a3-16p",
        "a3-pod",
    )
    assert ascend_sku_aliases("unregistered") == ()
    assert parse_npu_smi_topology("Phy-ID18 X HCCS_SW PIX") == (
        SmiTopologyRow("Phy-ID", 18, ("X", "HCCS_SW", "PIX")),
    )
    smi = parse_npu_smi_info("""
| NPU Name | Health | Power(W) Temp(C) |
| Chip | Bus-Id | AICore(%) HBM-Usage(MB) Memory-Usage(MB) |
+===+===+===+
| 0 910C | OK | 82.5 40 |
| 0 | 0000:C1:00.0 | 0 / 65536 30/1024 |
""")
    chip = smi.devices[0]
    assert (chip.aicore_util_pct, chip.hbm_used_mb, chip.hbm_total_mb) == (None, 0, 65536)


@pytest.mark.parametrize(("gemm_type", "family"), [("0", "GEMM_FFN"), ("1", "MoE_GMM")])
def test_taxonomy_and_reconciliation_keep_classification_and_ranking(
    gemm_type: str, family: str
) -> None:
    assert classify_cann_op(f"zn9deepgemm14bf16gemmimpl_gemmtypee{gemm_type}e").family == family
    assert classify_observed_kernel_signature("hcom_all_reduce_aicpukernel_0_1", "") == (
        "collective",
        "allreduce",
    )
    grade = grade_law5_summary(
        "tier3_blind_ood_12pct",
        12.0,
        ranking=((1.0, 2.0), (2.0, 3.0), (3.0, 4.0)),
    )
    assert (grade.passed, grade.kendall_tau) == (True, 1.0)


def test_screen_decoding_retains_knob_coercion_and_exact_numeric_types() -> None:
    row = {
        "candidate_id": "trial",
        "status": "queued",
        "hbm_feasible": True,
        "predicted_metric": 7,
        "target_knobs": [("tp", 2), ("batch", 4)],
    }
    batch = {"schema_version": "sim-screen-result/1", "metric_name": "ttft", "candidates": [row]}
    result = decode_sim_screen(batch)
    assert result.metric_unit == "ms"
    assert result.candidates[0].target_knobs == (("batch", "4"), ("tp", "2"))
    assert type(result.candidates[0].predicted_metric) is float
    with pytest.raises(ValueError, match="predicted_metric must be a finite number or null"):
        decode_sim_screen({**batch, "candidates": [{**row, "predicted_metric": True}]})


def test_ir_replay_reconstructs_bindings_and_normalizes_sharding() -> None:
    binding = ResolvedDeploymentBinding(
        binding_sha256="a" * 64,
        stack_id="test",
        stack_revision="1",
        role="colocated",
        hw_arch="A3",
        hccl_expansion_by_comm=(),
        capture_mode_by_phase=(),
        capture_domains=(ResolvedCaptureDomainBinding("decode", "requests", (1, 4)),),
        kv_transfer_protocol=KvTransferProtocol.HCCS_DIRECT,
    )
    row = {**asdict(binding), "kv_transfer_protocol": "hccs_direct"}
    assert ResolvedDeploymentBinding.from_replay_row(row) == binding
    assert row["capture_domains"][0]["buckets"] == (1, 4)
    assert row["schema_version"] == "mindie.deployment-binding/1"

    plan = LinearShardingPlan(
        (
            (LinearShardingRole.LOGITS, 2),
            (LinearShardingRole.ATTENTION_OUTPUT, 1),
            (LinearShardingRole.ATTENTION_INPUT, 4),
        )
    )
    assert plan.placements == (
        (LinearShardingRole.ATTENTION_INPUT, 4),
        (LinearShardingRole.LOGITS, 2),
    )


def test_ir_codec_keeps_enum_tags_and_validation_messages() -> None:
    digest = "a" * 64
    record = CalibrationRecord(
        "fit",
        CalibrationScope.OP_FAMILY_CURVE,
        "Ascend910B4",
        ChipArch.ASCEND_910B_A2,
        "matrix",
        None,
        digest,
        digest,
        CalibrationSplit.HELDOUT,
        2.0,
        1.0,
        2.0,
        0.0,
        1,
        (digest,),
    )
    encoded = codec.encode(record)
    assert (encoded["__type__"], encoded["scope"], encoded["split"]) == (
        "CalibrationRecord",
        "op_family_curve",
        "heldout",
    )
    assert codec.loads(codec.dumps(record), expect=CalibrationRecord) == record
    assert str(record.split) == "CalibrationSplit.HELDOUT"
    with pytest.raises(ValueError, match=r"forbids non-TRAIN record 'fit' \(split=heldout\)"):
        CalibrationOverlay("fit", record.sku, record.chip_arch, digest, (record,), (), ())

    precision = PrecisionSpec(
        weight_dtype=DType.BF16,
        activation_dtype=DType.BF16,
        compute_dtype=DType.BF16,
        kv_dtype=DType.BF16,
        output_dtype=DType.BF16,
        accumulate_dtype=DType.FP32,
        act_scale_dtype=None,
        weight_scale_dtype=None,
        draft_dtype=None,
        weight_offset_dtype=None,
        act_group_size=None,
        weight_group_size=None,
        quant_recipe="",
        precision_policy_id="test",
    )
    layer = LayerPatternSpec(
        "layer",
        (0,),
        AttentionKind.MHA,
        FfnKind.DENSE_SWIGLU,
        AttentionSpec(AttentionKind.MHA, 8, 8, 64, 64, 0, False, False, None, 1e-5),
        None,
        None,
        None,
        1024,
        precision,
        None,
        False,
    )
    assert codec.loads(codec.dumps(layer), expect=LayerPatternSpec) == layer
    with pytest.raises(ValueError, match="ffn_kind=dense_swiglu requires dense_intermediate_size"):
        replace(layer, dense_intermediate_size=None)
