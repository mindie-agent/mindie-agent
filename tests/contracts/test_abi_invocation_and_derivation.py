# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0 tests for ABI invocation IR, 10-ecosystem SSOT parity, and 2-stage derivation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from mindie_agent import contracts
from mindie_agent.contracts import (
    ABI_ECOSYSTEMS,
    DEFAULT_ABI_REGISTRY,
    AbiArityVariant,
    AbiAttrArg,
    AbiAttrTemplate,
    AbiInvocationSpec,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    AbiTensorArg,
    CallsiteFixedAttr,
    CaptureContext,
    derive_captured_abi_invocation,
    lookup_abi_signature,
    register_abi_templates,
)

pytestmark = pytest.mark.tier0

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_abi_invocation_fail_closed_invariants_and_digest() -> None:
    x1 = AbiTensorArg(
        abi_index=0,
        name="x1",
        direction="input",
        role="activation",
        state="tensor",
        shape=(128, 7168),
        dtype="int8",
        storage_format="ND",
        provenance="observed",
    )
    x2 = AbiTensorArg(
        abi_index=1,
        name="x2",
        direction="input",
        role="weight",
        state="tensor",
        shape=(2048, 7168),
        physical_shape=(128, 224, 16, 32),
        dtype="int8",
        storage_format="FRACTAL_NZ",
        provenance="observed",
    )
    out = AbiTensorArg(
        abi_index=0,
        name="out",
        direction="output",
        role="activation",
        state="tensor",
        shape=(128, 2048),
        dtype="bf16",
        storage_format="ND",
        provenance="observed",
    )
    spec = AbiInvocationSpec(
        abi_id="aclnnQuantMatmulV4",
        symbol="aclnnQuantMatmulV4",
        ecosystem="cann_aclnn",
        family="matrix",
        source_origin="captured_csv",
        status="complete",
        inputs=(x1, x2),
        outputs=(out,),
        attrs=(
            AbiAttrArg("m", 128, "int", True, "derived_from_shapes", "x1_leading_prod"),
            AbiAttrArg("transpose_b", True, "bool", True, "derived_from_shapes", "nd_weight_n_k"),
        ),
    )
    assert spec.schema_version == "mindie.abi_invocation/1"
    rendered = spec.render_call_signature()
    assert "aclnnQuantMatmulV4[cann_aclnn]" in rendered
    assert "x2: int8[2048,7168|phys=128,224,16,32]@FRACTAL_NZ" in rendered
    assert "status=complete" in rendered
    assert spec.to_compact_dict()["signature_digest"] == spec.signature_digest()

    # Negative: complete status with unobserved required attr
    with pytest.raises(ValueError, match="missing_required_attrs"):
        AbiInvocationSpec(
            abi_id="aclnnFusedInferAttentionScoreV3",
            symbol="aclnnFusedInferAttentionScoreV3",
            ecosystem="cann_aclnn",
            family="attention",
            source_origin="captured_csv",
            status="complete",
            inputs=(x1,),
            outputs=(out,),
            attrs=(AbiAttrArg("sparse_mode", None, "int", True, "unobserved"),),
            missing_required_attrs=("sparse_mode",),
        )

    # Negative: complete status with missing required input + enforced missing_required_inputs parity
    x2_absent = AbiTensorArg(
        abi_index=1,
        name="x2",
        direction="input",
        role="weight",
        state="absent",
        optional=False,
        provenance="unobserved",
    )
    with pytest.raises(ValueError, match="missing_required_inputs mismatch"):
        AbiInvocationSpec(
            abi_id="aclnnMatmul",
            symbol="aclnnMatmul",
            ecosystem="cann_aclnn",
            family="matrix",
            source_origin="captured_csv",
            status="partial_missing_shapes",
            inputs=(x1, x2_absent),
            outputs=(out,),
            attrs=(),
            missing_required_inputs=(),
        )
    with pytest.raises(ValueError, match="missing_required_inputs"):
        AbiInvocationSpec(
            abi_id="aclnnMatmul",
            symbol="aclnnMatmul",
            ecosystem="cann_aclnn",
            family="matrix",
            source_origin="captured_csv",
            status="complete",
            inputs=(x1, x2_absent),
            outputs=(out,),
            attrs=(),
            missing_required_inputs=("x2",),
        )
    with pytest.raises(ValueError, match="duplicate input arg names"):
        AbiInvocationSpec(
            abi_id="aclnnMatmul",
            symbol="aclnnMatmul",
            ecosystem="cann_aclnn",
            family="matrix",
            source_origin="captured_csv",
            status="complete",
            inputs=(x1, x1),
            outputs=(out,),
            attrs=(),
        )

    # Negative: unobserved provenance with non-None value
    with pytest.raises(ValueError, match="value=None"):
        AbiAttrArg("transpose_b", False, "bool", True, "unobserved")

    # Negative: non-unobserved with None value
    with pytest.raises(ValueError, match="cannot have value=None"):
        AbiAttrArg("epsilon", None, "float", False, "observed")

    # Negative: bool passed for int and NaN float
    with pytest.raises(ValueError, match="expects int"):
        AbiAttrArg("num_heads", True, "int", True, "observed")
    with pytest.raises(ValueError, match="non-finite"):
        AbiAttrArg("scale_value", float("nan"), "float", True, "observed")

    # Negative: derived_from_callsite_source without source_ref
    with pytest.raises(ValueError, match="requires non-empty source_ref"):
        AbiAttrArg("group_list_type", 1, "int", True, "derived_from_callsite_source")

    # Positive: derived_from_callsite_source with pinned source_ref
    cited = AbiAttrArg(
        "group_list_type",
        1,
        "int",
        True,
        "derived_from_callsite_source",
        "callsite_fixed:vllm-ascend",
        source_ref="vllm-ascend:vllm_ascend/ops/fused_moe.py#L142",
    )
    assert "[callsite_src]" in cited.render_attr()
    assert cited.to_compact_dict()["source_ref"].startswith("vllm-ascend:")


def test_abi_signatures_parity_with_profiler_and_sim_matrices() -> None:
    # 1. All 10 Ascend ecosystems present
    present_ecosystems = {tmpl.ecosystem for tmpl in DEFAULT_ABI_REGISTRY.all_templates()}
    assert set(ABI_ECOSYSTEMS) == present_ecosystems

    # 2. 100% parity with profiler/data/ascend_op_abi_registry.json (all 53 ops + aliases)
    prof_path = REPO_ROOT / "mindie_agent/profiler/data/ascend_op_abi_registry.json"
    prof_reg = json.loads(prof_path.read_text(encoding="utf-8"))
    assert len(prof_reg["operators"]) == 53
    for op_name, op_spec in prof_reg["operators"].items():
        tmpl = DEFAULT_ABI_REGISTRY.get(op_name)
        assert tmpl is not None, f"Missing profiler operator {op_name} in abi_signatures"
        slot_specs = op_spec["c_abi_slots"]["slot_specs"]
        exp_inputs = [s["name"] for s in slot_specs["inputs"]]
        exp_outputs = [s["name"] for s in slot_specs["outputs"]]
        assert [s.name for s in tmpl.inputs] == exp_inputs, f"Input slot order mismatch for {op_name}"
        assert [s.name for s in tmpl.outputs] == exp_outputs, f"Output slot order mismatch for {op_name}"
    for alias in prof_reg["aliases"]:
        assert lookup_abi_signature(name=alias) is not None, f"Unresolved profiler alias {alias}"

    # 3. 100% coverage of sim/_data/abi/cann_abi_matrix_{a2,a3,a5}.json available entries
    for chip in ("a2", "a3", "a5"):
        matrix_path = REPO_ROOT / f"mindie_agent/sim/_data/abi/cann_abi_matrix_{chip}.json"
        matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
        for entry in matrix["entries"]:
            if not entry.get("available_on_device"):
                continue
            hit = lookup_abi_signature(
                op_type=entry["abi_id"],
                name=entry["symbol_or_kernel"],
            )
            assert hit is not None, (
                f"Sim {chip} available entry {entry['abi_id']} / {entry['symbol_or_kernel']} "
                "missing from abi_signatures"
            )

    # 4. Execution-core fallback rejection & zero fuzzy-prefix guessing
    for core in ("AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV", "AI_CPU", "HCCL"):
        assert lookup_abi_signature(op_type=core, name=core) is None
    assert lookup_abi_signature(op_type="aclnnMatmulBogusV999", name="aclnnMatmulBogusV999") is None


def test_derivation_matrix_quant_and_anti_fabrication_guards() -> None:
    # Non-square ND MatMul derives transpose_b=True
    mm = derive_captured_abi_invocation(
        op_type="MatMulV3",
        name="aclnnMatmul_MatMulV3Common_MatMulV3",
        input_shapes="128,7168;2048,7168",
        input_dtypes="DT_BF16;DT_BF16",
        input_formats="ND;ND",
        output_shapes="128,2048",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert mm.status == "complete"
    assert mm.attr_map()["transpose_b"].value is True
    assert mm.attr_map()["transpose_b"].provenance == "derived_from_shapes"
    assert (mm.attr_map()["m"].value, mm.attr_map()["n"].value, mm.attr_map()["k"].value) == (128, 2048, 7168)

    # Square MatMul K == N guard: MUST keep transpose_b unobserved
    sq = derive_captured_abi_invocation(
        op_type="aclnnMatmul",
        input_shapes="128,4096;4096,4096",
        input_dtypes="DT_BF16;DT_BF16",
        input_formats="ND;ND",
        output_shapes="128,4096",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert sq.status == "partial_missing_attrs"
    assert sq.attr_map()["transpose_b"].provenance == "unobserved"
    assert sq.attr_map()["transpose_b"].value is None
    assert "transpose_b" in sq.missing_required_attrs
    assert "square_weight_transpose_ambiguous" in sq.notes

    # QuantMatmulV4 with pertoken + perchannel + FRACTAL_NZ physical shape
    qmm = derive_captured_abi_invocation(
        op_type="aclnnQuantMatmulV4",
        input_shapes="48,5120;256,320,16,32;8192;;48;",
        input_dtypes="INT8;INT8;DT_BF16;DT_UNDEFINED;FLOAT;DT_UNDEFINED",
        input_formats="ND;FRACTAL_NZ;ND;NULL;ND;NULL",
        output_shapes="48,8192",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert qmm.status == "complete"
    q_attrs = qmm.attr_map()
    assert q_attrs["transpose_b"].value is False
    assert q_attrs["quant_mode"].value == "pertoken_perchannel"
    assert q_attrs["has_bias"].value is False
    assert q_attrs["has_offset"].value is False
    assert qmm.input_map()["offset"].state == "null"
    assert qmm.input_map()["pertoken_scale"].shape == (48,)

    # Uncatalogued op preserves lossless positional slots as unknown_abi
    unk = derive_captured_abi_invocation(
        op_type="aclnnMatmulBogusV999",
        name="aclnnMatmulBogusV999",
        input_shapes="16,64;;32,64",
        input_dtypes="DT_BF16;DT_UNDEFINED;DT_BF16",
        input_formats="ND;NULL;ND",
        output_shapes="16,32",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert unk.status == "unknown_abi"
    assert unk.ecosystem == "unknown"
    assert [a.state for a in unk.inputs] == ["tensor", "null", "tensor"]
    assert unk.inputs[2].shape == (32, 64)


def test_derivation_attention_mla_linear_moe_hccl_and_callsite_source() -> None:
    # 1. 4D ambiguous FIA without model_config keeps input_layout unobserved
    ambig_fia = derive_captured_abi_invocation(
        op_type="FusedInferAttentionScore",
        name="aclnnFusedInferAttentionScoreV3",
        input_shapes="2,32,32,128;2,32,32,128;2,32,32,128",
        input_dtypes="DT_BF16;DT_BF16;DT_BF16",
        input_formats="ND;ND;ND",
        output_shapes="2,32,32,128;",
        output_dtypes="DT_BF16;FLOAT",
        output_formats="ND;ND",
    )
    assert ambig_fia.status == "partial_missing_attrs"
    assert ambig_fia.attr_map()["input_layout"].provenance == "unobserved"
    assert "4d_qkv_layout_ambiguous_bsnd_vs_bnsd" in ambig_fia.notes
    assert "scale_value" in ambig_fia.missing_required_attrs
    assert "sparse_mode" in ambig_fia.missing_required_attrs

    # 2. 4D FIA with CaptureContext(num_attention_heads=16) resolves BSND when D1 != D2
    ctx_fia = derive_captured_abi_invocation(
        op_type="FusedInferAttentionScore",
        name="aclnnFusedInferAttentionScoreV3",
        input_shapes="4,1,16,128;512,128,4,128;512,128,4,128;;;;;;;;;;4,32",
        input_dtypes="DT_BF16;DT_BF16;DT_BF16;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;INT32",
        input_formats="ND;ND;ND;NULL;NULL;NULL;NULL;NULL;NULL;NULL;NULL;NULL;ND",
        output_shapes="4,1,16,128;",
        output_dtypes="DT_BF16;FLOAT",
        output_formats="ND;ND",
        context=CaptureContext.from_model_config(
            {"num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128},
            softmax_scale=0.0883883476,
        ),
        explicit_attrs={"sparse_mode": 0, "inner_precise": 0, "actual_seq_lengths_kv": (128,) * 4},
    )
    assert ctx_fia.status == "complete"
    assert ctx_fia.attr_map()["input_layout"].value == "BSND"
    assert ctx_fia.attr_map()["input_layout"].provenance == "derived_from_context"
    assert ctx_fia.attr_map()["block_size"].value == 128
    assert ctx_fia.attr_map()["scale_value"].provenance == "derived_from_context"
    assert ctx_fia.attr_map()["sparse_mode"].provenance == "observed"

    # 3. Callsite-fixed attr provenance precedence:
    #    observed > derived_from_shapes > derived_from_context > derived_from_callsite_source > unobserved
    custom_gmm = AbiSignatureTemplate(
        abi_id="aclnnGroupedMatmulTestCallsite",
        family="grouped_moe",
        ecosystem="cann_aclnn",
        inputs=(
            AbiSlotTemplate("x", "x", "input", "activation"),
            AbiSlotTemplate("weight", "weight", "input", "weight"),
            AbiSlotTemplate("group_list", "group_list", "input", "group_list"),
        ),
        outputs=(AbiSlotTemplate("out", "out", "output", "activation"),),
        attrs=(
            AbiAttrTemplate("tokens", "int", False),
            AbiAttrTemplate("num_experts", "int", False),
            AbiAttrTemplate("k", "int", False),
            AbiAttrTemplate("n", "int", False),
            AbiAttrTemplate("transpose_b", "bool", True),
            AbiAttrTemplate("group_list_type", "int", True),
            AbiAttrTemplate("split_item", "int", True),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="group_list_type",
                value=1,
                value_kind="int",
                source_ref="vllm-ascend:vllm_ascend/ops/fused_moe.py#L142",
            ),
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="split_item",
                value=3,
                value_kind="int",
                source_ref="vllm-ascend:vllm_ascend/ops/fused_moe.py#L143",
            ),
        ),
    )
    custom_reg = register_abi_templates((custom_gmm,))
    # Without framework -> group_list_type & split_item remain unobserved!
    gmm_no_fw = derive_captured_abi_invocation(
        op_type="aclnnGroupedMatmulTestCallsite",
        input_shapes="64,1024;8,1024,512;8",
        input_dtypes="DT_BF16;DT_BF16;INT64",
        input_formats="ND;ND;ND",
        output_shapes="64,512",
        output_dtypes="DT_BF16",
        output_formats="ND",
        registry=custom_reg,
    )
    assert gmm_no_fw.status == "partial_missing_attrs"
    assert gmm_no_fw.missing_required_attrs == ("group_list_type", "split_item")

    # With framework="vllm-ascend" + explicit override on split_item -> callsite_source fills
    # group_list_type while explicit observed wins on split_item!
    gmm_fw = derive_captured_abi_invocation(
        op_type="aclnnGroupedMatmulTestCallsite",
        input_shapes="64,1024;8,1024,512;8",
        input_dtypes="DT_BF16;DT_BF16;INT64",
        input_formats="ND;ND;ND",
        output_shapes="64,512",
        output_dtypes="DT_BF16",
        output_formats="ND",
        registry=custom_reg,
        framework="vllm-ascend",
        explicit_attrs={"split_item": 2},
    )
    assert gmm_fw.status == "complete"
    assert gmm_fw.attr_map()["group_list_type"].value == 1
    assert gmm_fw.attr_map()["group_list_type"].provenance == "derived_from_callsite_source"
    assert gmm_fw.attr_map()["group_list_type"].source_ref == "vllm-ascend:vllm_ascend/ops/fused_moe.py#L142"
    assert gmm_fw.attr_map()["split_item"].value == 2
    assert gmm_fw.attr_map()["split_item"].provenance == "observed"

    # 4. HCCL AllGather derives world_size from shapes, while AllReduce guards world_size
    ag = derive_captured_abi_invocation(
        op_type="hcom_allGather_",
        name="hcom_allGather_123_0_1",
        input_shapes="128,1024",
        input_dtypes="DT_BF16",
        input_formats="ND",
        output_shapes="1024,1024",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert ag.status == "complete"
    assert ag.attr_map()["world_size"].value == 8
    assert ag.attr_map()["world_size"].provenance == "derived_from_shapes"

    ar = derive_captured_abi_invocation(
        op_type="hcom_allReduce_",
        name="hcom_allReduce_123_0_1",
        input_shapes="128,1024",
        input_dtypes="DT_BF16",
        input_formats="ND",
    )
    assert ar.status == "partial_missing_attrs"
    assert ar.attr_map()["world_size"].provenance == "unobserved"
    assert "allreduce_world_size_not_shape_observable" in ar.notes

    # 5. SwiGlu & RmsNorm + CausalConv1d
    sw = derive_captured_abi_invocation(
        op_type="SwiGlu",
        input_shapes="48,17408",
        input_dtypes="DT_BF16",
        input_formats="ND",
        output_shapes="48,8704",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert sw.status == "complete"
    assert sw.attr_map()["intermediate_dim"].value == 8704

    conv = derive_captured_abi_invocation(
        op_type="CausalConv1d",
        input_shapes="64,2048;4,2048;2048;16,3,2048;16;16;17",
        input_dtypes="DT_BF16;DT_BF16;DT_BF16;DT_BF16;BOOL;INT32;INT32",
        input_formats="ND;ND;ND;ND;ND;ND;ND",
        output_shapes="64,2048",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert conv.status == "complete"
    assert conv.attr_map()["channels"].value == 2048
    assert conv.attr_map()["kernel_width"].value == 4
    assert conv.attr_map()["is_varlen"].value is True
    assert conv.attr_map()["batch_size"].value == 16


def test_real_kernel_details_csv_rows_end_to_end() -> None:
    fixtures = (
        REPO_ROOT / "tests/profiler/fixtures/attention_cache_contracts/a5_fia_paged_probe.csv",
        REPO_ROOT / "tests/profiler/fixtures/attention_cache_contracts/a3_kimi_four_layer_mla.csv",
        REPO_ROOT / "tests/profiler/fixtures/attention_cache_contracts/a3_qwen35.csv",
    )
    parsed_specs: list[AbiInvocationSpec] = []
    for csv_path in fixtures:
        with csv_path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                if idx >= 5:
                    break
                spec = derive_captured_abi_invocation(
                    op_type=row.get("OP Type") or row.get("Type"),
                    name=row.get("Op Name") or row.get("Name"),
                    task_type=row.get("Task Type") or row.get("Accelerator Core"),
                    input_shapes=row.get("Input Shapes"),
                    input_dtypes=row.get("Input Data Types"),
                    input_formats=row.get("Input Formats"),
                    output_shapes=row.get("Output Shapes"),
                    output_dtypes=row.get("Output Data Types"),
                    output_formats=row.get("Output Formats"),
                    source_origin="captured_csv",
                )
                assert spec.schema_version == "mindie.abi_invocation/1"
                assert spec.status != "unknown_abi", f"Unexpected unknown_abi for row {row}"
                parsed_specs.append(spec)

    assert len(parsed_specs) >= 6
    fia_specs = [s for s in parsed_specs if "FusedInferAttentionScore" in s.abi_id]
    assert fia_specs
    assert fia_specs[0].input_map()["query"].shape is not None
    assert fia_specs[0].render_call_signature()
    assert contracts.AbiInvocationSpec is AbiInvocationSpec


def test_derivation_mla_indexer_mx_pergroup_tensor_list_and_missing_shapes() -> None:
    # 1. MX microscale fp8_e8m0 scale inversion
    mx = derive_captured_abi_invocation(
        op_type="aclnnQuantMatmulV4",
        input_shapes="128,4096;2048,4096;128,128;;;",
        input_dtypes="DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED",
        input_formats="ND;ND;ND;NULL;NULL;NULL",
        output_shapes="128,2048",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert mx.status == "complete"
    assert mx.attr_map()["quant_mode"].value == "mx_microscale"
    assert mx.attr_map()["group_size"].value == 32

    # 2. Pergroup scale inversion + non-divisible ambiguity guard
    pg = derive_captured_abi_invocation(
        op_type="aclnnQuantMatmulV4",
        input_shapes="64,4096;1024,4096;32,1024;;;",
        input_dtypes="DT_BF16;INT4;DT_BF16;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED",
        input_formats="ND;ND;ND;NULL;NULL;NULL",
        output_shapes="64,1024",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert pg.attr_map()["quant_mode"].value == "pergroup"
    assert pg.attr_map()["group_size"].value == 128

    ambig_pg = derive_captured_abi_invocation(
        op_type="aclnnQuantMatmulV4",
        input_shapes="64,4096;1024,4096;30,1024;;;",
        input_dtypes="DT_BF16;INT4;DT_BF16;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED",
        input_formats="ND;ND;ND;NULL;NULL;NULL",
        output_shapes="64,1024",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert "scale_group_size_ambiguous" in ambig_pg.notes
    assert ambig_pg.attr_map()["group_size"].provenance == "unobserved"

    # 3. Missing required tensor input -> partial_missing_shapes
    missing_x2 = derive_captured_abi_invocation(
        op_type="aclnnMatmul",
        input_shapes="128,4096;",
        input_dtypes="DT_BF16;DT_UNDEFINED",
        input_formats="ND;NULL",
        output_shapes="128,2048",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert missing_x2.status == "partial_missing_shapes"
    assert missing_x2.missing_required_inputs == ("x2",)

    # 4. Extra unmatched non-null input tensor is preserved
    extra = derive_captured_abi_invocation(
        op_type="aclnnMatmul",
        input_shapes="128,4096;2048,4096;128,2048",
        input_dtypes="DT_BF16;DT_BF16;DT_BF16",
        input_formats="ND;ND;ND",
        output_shapes="128,2048",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert len(extra.extra_unmatched_inputs) == 1
    assert extra.extra_unmatched_inputs[0].shape == (128, 2048)

    # 5. GroupedMatmulV4 tensor_list span binding
    gmm_list = derive_captured_abi_invocation(
        op_type="aclnnGroupedMatmulV4",
        input_shapes="64,1024;32,1024;8,1024,512;8,1024,512;;;;;;;8;;;",
        input_dtypes="DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;INT64;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED",
        input_formats="ND;ND;ND;ND;NULL;NULL;NULL;NULL;NULL;NULL;ND;NULL;NULL;NULL",
        output_shapes="64,512",
        output_dtypes="DT_BF16",
        output_formats="ND",
        input_tensor_list_lengths={"x": 2, "weight": 2},
    )
    assert gmm_list.input_map()["x"].state == "tensor_list"
    assert len(gmm_list.input_map()["x"].list_items) == 2
    assert gmm_list.input_map()["weight"].state == "tensor_list"
    assert gmm_list.input_map()["group_list"].shape == (8,)

    # 6. LightningIndexer + MlaPrologV2 + ChunkGatedDeltaRule + RmsNorm
    idx_spec = derive_captured_abi_invocation(
        op_type="LightningIndexer",
        input_shapes="4096,32,128;703,128,1,128;4096,32;1",
        input_dtypes="DT_BF16;DT_BF16;INT32;INT32",
        input_formats="ND;ND;ND;ND",
        output_shapes="4096,32,2048",
        output_dtypes="INT32",
        output_formats="ND",
    )
    assert idx_spec.attr_map()["indexer_heads"].value == 32
    assert idx_spec.attr_map()["indexer_head_dim"].value == 128
    assert idx_spec.attr_map()["block_size"].value == 128

    gdn = derive_captured_abi_invocation(
        op_type="ChunkGatedDeltaRule",
        input_shapes="2,16,64,128;2,16,64,128;2,16,64,128;2,16,64;2,16,64;2,16,128,128;3",
        input_dtypes="DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;INT64",
        input_formats="ND;ND;ND;ND;ND;ND;ND",
        output_shapes="2,16,64,128;2,16,128,128",
        output_dtypes="DT_BF16;FLOAT",
        output_formats="ND;ND",
    )
    assert gdn.status == "complete"
    assert gdn.attr_map()["head_k_dim"].value == 128

    norm = derive_captured_abi_invocation(
        op_type="aclnnRmsNorm",
        input_shapes="4,5120;5120",
        input_dtypes="DT_BF16;DT_BF16",
        input_formats="ND;ND",
        output_shapes="4,5120;4,1",
        output_dtypes="DT_BF16;FLOAT",
        output_formats="ND;ND",
        context=CaptureContext.from_model_config({"rms_norm_eps": 1e-6}),
    )
    assert norm.status == "complete"
    assert norm.attr_map()["epsilon"].value == 1e-6
    assert norm.attr_map()["epsilon"].provenance == "derived_from_context"


def test_v3b_veto_regressions_non_paged_4d_arity_digest_unicode_and_conv() -> None:
    # VETO-1: Non-paged 4D BSND and BNSD (without block_table) NEVER emit block_size
    non_paged_bsnd = derive_captured_abi_invocation(
        op_type="FusedInferAttentionScore",
        name="aclnnFusedInferAttentionScoreV3",
        input_shapes="2,32,16,128;2,32,4,128;2,32,4,128",
        input_dtypes="DT_BF16;DT_BF16;DT_BF16",
        input_formats="BSND;BSND;BSND",
        output_shapes="2,32,16,128;",
        output_dtypes="DT_BF16;FLOAT",
        output_formats="BSND;ND",
    )
    assert non_paged_bsnd.attr_map()["input_layout"].value == "BSND"
    assert non_paged_bsnd.attr_map()["num_kv_heads"].value == 4
    assert non_paged_bsnd.attr_map()["block_size"].provenance == "unobserved"
    assert non_paged_bsnd.attr_map()["block_size"].value is None

    non_paged_bnsd = derive_captured_abi_invocation(
        op_type="FusedInferAttentionScore",
        name="aclnnFusedInferAttentionScoreV3",
        input_shapes="2,16,32,128;2,4,32,128;2,4,32,128",
        input_dtypes="DT_BF16;DT_BF16;DT_BF16",
        input_formats="BNSD;BNSD;BNSD",
        output_shapes="2,16,32,128;",
        output_dtypes="DT_BF16;FLOAT",
        output_formats="BNSD;ND",
    )
    assert non_paged_bnsd.attr_map()["input_layout"].value == "BNSD"
    assert non_paged_bnsd.attr_map()["num_kv_heads"].value == 4
    assert non_paged_bnsd.attr_map()["block_size"].provenance == "unobserved"

    # VETO-2: AbiSignatureTemplate fail-closed arity_variant validation & split templates
    with pytest.raises(ValueError, match="unknown input slots"):
        AbiSignatureTemplate(
            abi_id="BrokenVariantOp",
            family="attention",
            ecosystem="cann_aclnn",
            inputs=(AbiSlotTemplate("query", "query", "input", "activation"),),
            outputs=(AbiSlotTemplate("out", "out", "output", "activation"),),
            arity_variants=(AbiArityVariant(1, 1, ("nonexistent_slot",), ("out",), "bad"),),
        )
    assert DEFAULT_ABI_REGISTRY.get("aclnnMatmulReduceScatterV2") is not None
    assert DEFAULT_ABI_REGISTRY.get("HcclAlltoAll") is not None
    assert lookup_abi_signature(name="hcom_alltoall_12_0_1").abi_id == "HcclAlltoAll"
    assert lookup_abi_signature(name="hcom_alltoallv_12_0_1").abi_id == "HcclAlltoAllV"

    # VETO-3: signature_digest distinguishes unknown_abi symbols, extra_unmatched, and normalizes -0.0
    u1 = derive_captured_abi_invocation(op_type="BogusOpAlpha", input_shapes="4,8", input_dtypes="DT_BF16", input_formats="ND")
    u2 = derive_captured_abi_invocation(op_type="BogusOpBeta", input_shapes="4,8", input_dtypes="DT_BF16", input_formats="ND")
    assert u1.signature_digest() != u2.signature_digest()

    e1 = derive_captured_abi_invocation(
        op_type="aclnnMatmul",
        input_shapes="4,8;16,8",
        input_dtypes="DT_BF16;DT_BF16",
        input_formats="ND;ND",
        output_shapes="4,16",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    e2 = derive_captured_abi_invocation(
        op_type="aclnnMatmul",
        input_shapes="4,8;16,8;4,16",
        input_dtypes="DT_BF16;DT_BF16;DT_BF16",
        input_formats="ND;ND;ND",
        output_shapes="4,16",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert e1.signature_digest() != e2.signature_digest()

    neg_zero = AbiAttrArg("scale_value", -0.0, "float", True, "observed")
    pos_zero = AbiAttrArg("scale_value", 0.0, "float", True, "observed")
    x = AbiTensorArg(0, "x", "input", "activation", "tensor", shape=(4,), dtype="bf16", storage_format="ND", provenance="observed")
    o = AbiTensorArg(0, "y", "output", "activation", "tensor", shape=(4,), dtype="bf16", storage_format="ND", provenance="observed")
    s_neg = AbiInvocationSpec("op", "op", "cann_aclnn", "norm", "captured_csv", "complete", (x,), (o,), (neg_zero,))
    s_pos = AbiInvocationSpec("op", "op", "cann_aclnn", "norm", "captured_csv", "complete", (x,), (o,), (pos_zero,))
    assert s_neg.signature_digest() == s_pos.signature_digest()

    # VETO-4: non-ASCII digits ('²') & invalid explicit_attrs on unknown_abi do not crash
    bad_shape_and_attrs = derive_captured_abi_invocation(
        op_type="UnknownCustomOp",
        input_shapes="12,²",
        input_dtypes="DT_BF16",
        input_formats="ND",
        explicit_attrs={
            "bad_nan": float("nan"),
            "bad_bool_list": [True, False],
            "bad_dict": {"nested": 1},
            "good_int": 7,
        },
    )
    assert bad_shape_and_attrs.status == "unknown_abi"
    assert bad_shape_and_attrs.inputs[0].state == "invalid"
    assert bad_shape_and_attrs.attr_map()["good_int"].value == 7
    assert any(n.startswith("rejected_attr_bad_nan") for n in bad_shape_and_attrs.notes)
    assert any(n.startswith("rejected_attr_bad_dict") for n in bad_shape_and_attrs.notes)

    # VETO-5: CausalConv1d 3D x + query_start_loc stays is_varlen=True, and aclnnWeightQuantBatchMatmulV2 alias
    conv_3d_varlen = derive_captured_abi_invocation(
        op_type="CausalConv1d",
        input_shapes="1,64,2048;4,2048;2048;16,3,2048;16;16;17",
        input_dtypes="DT_BF16;DT_BF16;DT_BF16;DT_BF16;BOOL;INT32;INT32",
        input_formats="ND;ND;ND;ND;ND;ND;ND",
        output_shapes="1,64,2048",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert conv_3d_varlen.attr_map()["is_varlen"].value is True
    assert conv_3d_varlen.attr_map()["batch_size"].value == 16
    assert lookup_abi_signature(name="aclnnWeightQuantBatchMatmulV2").abi_id == "aclnnWeightQuantBatchMatmulV2"


def test_structural_suffix_normalizers_and_split_subkernels() -> None:
    # Unseen HCCL numeric task-instance suffix
    assert (
        lookup_abi_signature(
            name="MatmulReduceScatterV2Mc2AicpuKernel_504_99_1",
            task_type="COMMUNICATION",
        ).abi_id
        == "MatmulReduceScatterV2Mc2AicpuKernel"
    )
    # Unseen 32-hex CANN binary-cache suffix routes structurally to aclnnSlice
    slice_tmpl = lookup_abi_signature(
        name="Slice_0123456789abcdef0123456789abcdef_high_performance_999"
    )
    assert slice_tmpl is not None and slice_tmpl.abi_id == "aclnnSlice"
    slice_spec = derive_captured_abi_invocation(
        name="Slice_0123456789abcdef0123456789abcdef_high_performance_999",
        input_shapes="16,64;2;2",
        input_dtypes="DT_BF16;INT64;INT64",
        input_formats="ND;ND;ND",
        output_shapes="16,32",
        output_dtypes="DT_BF16",
        output_formats="ND",
    )
    assert slice_spec.abi_id == "aclnnSlice"
    assert [arg.name for arg in slice_spec.inputs] == ["self", "offsets", "size"]

    # Unseen aclnnFoo_BarAiCore_MemSet resolves structurally to MemSet
    assert (
        lookup_abi_signature(name="aclnnFoo_BarAiCore_MemSet").abi_id == "MemSet"
    )
