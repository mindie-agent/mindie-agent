# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime parity checks for the shared, strictly typed domain contracts."""

import ast
import inspect
import sys
from importlib.util import resolve_name
from types import MappingProxyType, SimpleNamespace

import pytest
from mindie_agent.contracts import attention, fusion, matrix, moe, signatures, vocabulary

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("module", (attention, fusion, matrix, moe, signatures, vocabulary))
def test_domain_contract_imports_stay_in_the_stdlib_or_contracts(module):
    for node in ast.walk(ast.parse(inspect.getsource(module))):
        if isinstance(node, ast.Import):
            names = [entry.name for entry in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [resolve_name("." * node.level + (node.module or ""), module.__package__)]
        else:
            continue
        for name in names:
            assert (
                name.split(".", 1)[0] in sys.stdlib_module_names
                or name == "mindie_agent.contracts"
                or name.startswith("mindie_agent.contracts.")
            ), f"{module.__name__}:{node.lineno} imports {name}"


def _capture(kind, inputs, outputs):
    return SimpleNamespace(
        kind=kind,
        input_shapes=tuple(shape for shape, _, _ in inputs),
        input_dtypes=tuple(dtype for _, dtype, _ in inputs),
        input_formats=tuple(layout for _, _, layout in inputs),
        output_shapes=tuple(shape for shape, _, _ in outputs),
        output_dtypes=tuple(dtype for _, dtype, _ in outputs),
        output_formats=tuple(layout for _, _, layout in outputs),
    )


def test_fused_situ_projection_and_native_descriptor_diagnostic():
    x = ((2, 128), "bf16", "ND")
    y = ((2, 64), "fp8_e4m3", "ND")
    scale = ((2, 1, 2), "fp8_e8m0", "ND")
    row = _capture("SituMxQuant", (x,), (y, scale))

    expected = ("situ_mxquant_active", "SituMxQuant", x, y, scale)
    assert fusion.observed_fused_contract(row) == expected
    assert signatures.observed_contract(row) == expected
    assert signatures.observed_contract_scope(row)["unobserved_fields"] == [
        "beta", "linear_beta", "activate_left", "axis", "rounding_mode",
    ]

    row.kind = fusion.QKV_NORM_ROPE
    assert signatures.observed_contract(row) is None
    diagnostic = fusion.fused_contract_diagnostic(row)
    assert diagnostic["reason"] == "incomplete_native_tensor_slots"
    assert diagnostic["observed_output_slots"] == 2
    assert diagnostic["required_output_slots"] == 4
    assert diagnostic["captured_descriptor"] == (
        "native_tensor_abi", fusion.QKV_NORM_ROPE, (x,), (y, scale),
    )


def test_dynamic_quant_v2_preserves_materialized_offset():
    x = ((3, 64), "bf16", "ND")
    y = ((3, 64), "int8", "ND")
    scale = ((3,), "fp32", "ND")
    kind = "DynamicQuantV2"
    native = ("native_tensor_abi", kind, (x,), (y, scale, scale))

    expected = ("dynamic_quant_v2_active", kind, x, y, scale, scale)
    assert moe.quant_fusion_contract(native) == (expected, None)
    assert signatures.observed_contract(_capture(kind, native[2], native[3])) == expected
    missing_offset = _capture(kind, (x,), (y, scale))
    assert signatures.observed_contract(missing_offset) is None
    assert signatures.observed_contract_diagnostic(missing_offset)["reason"] == "unsupported_native_tensor_slots"


def test_paged_fia_table_survives_unrelated_metadata_gap():
    query = ((2, 4, 16), "bf16", "ND")
    key = ((3, 8, 32), "bf16", "ND")
    value = ((3, 8, 32), "bf16", "ND")
    empty = ((), "DT_UNDEFINED", "NULL")
    table = ((2, 5), "int32", "ND")
    kind = "FusedInferAttentionScore"
    row = _capture(kind, (query, key, value, empty, empty, empty, table), (query, empty))

    tail = ((8, 32), "bf16", "ND")
    assert attention.fia_block_table_slot(row) == 6
    assert signatures.observed_contract(row) == (
        "attention_paged_active_qkv", kind, query, (tail, tail), query, 2,
    )

    row.input_formats = ("ND", "ND", "ND", "", "NULL", "NULL", "ND")
    assert attention.fia_block_table_slot(row) == 6
    assert signatures.observed_contract(row) is None
    assert attention.attention_contract_diagnostic(row)["missing_fields"] == [
        "input[3].dtype", "input[3].format",
    ]


def test_quantized_matrix_accumulator_projection():
    x = ((3, 32), "int8", "ND")
    weight = ((2, 2, 16, 32), "int8", "FRACTAL_NZ")
    scale = ((64,), "fp32", "ND")
    y = ((3, 64), "int32", "ND")
    row = _capture("QuantBatchMatmulV3", (x, weight, scale), (y,))

    expected = ("matrix", (3, 64, 32), "int8", "int8", "int32", (), "")
    assert matrix.observed_matrix_contract(row) == expected
    assert signatures.observed_contract(row) == expected
    scope = matrix.matrix_contract_scope(row)
    assert scope["output_boundary"] == "integer_accumulator"
    assert scope["not_compared"][-2:] == ["subsequent_dequantization", "subsequent_activation"]


def test_router_hash_retains_optional_bias_positions():
    logits = ((3, 8), "bf16", "ND")
    absent = ((), None, None)
    tokens = ((3,), "int32", "ND")
    table = ((7, 2), "int32", "ND")
    vision_bias = ((8,), "bf16", "ND")
    weights = ((3, 2), "bf16", "ND")
    indices = ((3, 2), "int32", "ND")
    auxiliary = ((3, 8), "fp32", "ND")
    kind = "MoeGatingTopKHash"
    row = _capture(kind, (logits, absent, tokens, table, vision_bias), (weights, indices, auxiliary))

    assert signatures.observed_contract(row) == (
        "router_selection_active", kind, "hash_table", logits, weights, indices, absent, vision_bias,
    )


def test_layout_projection_keeps_only_primary_layernorm_output():
    x = ((3, 64), "bf16", "ND")
    affine = ((64,), "fp32", "ND")
    stats = ((3, 1), "fp32", "ND")
    row = _capture("LayerNormV3", (x, affine, affine), (x, stats, stats))

    assert vocabulary.observed_layout_contract(row) == ("layernorm_active", "LayerNormV3", x, affine, affine, x)
    assert vocabulary.layout_contract_diagnostic(row)["contract_family"] == "layernorm_active"


def test_bench_plan_wire_seal_matches_frozen_base():
    seal = "b32441b560ecb88e2e88d13c4920651958d9639869b783bc622abbe08413e4fb"
    payload = {
        "schema": matrix.BENCH_PLAN_SCHEMA,
        "cases": [{"case_id": "tile"}],
        "reverse_index": {"tile": [{"source": "observation"}]},
        "plan_sha256": seal,
    }
    assert matrix.verify_bench_plan_wire(payload) == seal
    payload["cases"] = [{"case_id": "other"}]
    with pytest.raises(ValueError, match="^bench_plan_sha256_mismatch$"):
        matrix.verify_bench_plan_wire(payload)


def test_signatures_keep_lane_normalization_and_tristate_matching():
    event = SimpleNamespace(
        input_shapes="2,64", input_dtypes="DT_BF16", input_formats="nd",
        output_shapes="2,64", output_dtypes="BF16", output_formats="ND",
    )
    binding = {
        "typed": {
            "shapes": {"inputs": [[2, 64]], "outputs": [[2, 64]]},
            "input_dtypes": ["BF16"], "output_dtypes": ["DT_BF16"],
            "input_formats": ["ND"], "output_formats": ["ND"],
        },
    }
    assert signatures.event_signature(event) == (((2, 64), (2, 64)), ("bf16", "bf16"))
    assert signatures.native_call_signature_match(binding, event) is True
    event.output_formats = ""
    assert signatures.native_call_signature_match(binding, event) is None
    event.output_formats = "FRACTAL_NZ"
    assert signatures.native_call_signature_match(binding, event) is False

    expected_windows = {2, 3, 4}
    assert expected_windows == signatures.CAUSAL_CONV_KERNEL_WIDTHS
    assert signatures.MOE_INIT_SCALE_GROUP == 32
    assert signatures.MX_SCALE_BLOCK_ELEMENTS == 64
    assert vocabulary._norm_dtype(' "DT_BF16" ') == "bf16"
    assert vocabulary._norm_dtype("vendor_dtype") == "vendor_dtype"


def test_native_abi_retains_slot_positions_and_frozen_digest():
    slots = [
        {"shape": [2, 64], "dtype": "DT_BF16", "layout": "ND"},
        {"present": False},
        ((), "DT_UNDEFINED", "NULL"),
        ((), "DT_FLOAT", "ND"),
    ]
    outputs = [((2, 64), "BF16", "ND")]
    abi = vocabulary.native_abi_from_slots("Example", slots, outputs)
    digest = "sha256:7ed36ae595e7b33c3e8da2deb5b5dec927dd4ba6dd5b3c215df26b6ebe494a6c"

    assert [(slot["position"], slot["quality"]) for slot in abi["inputs"]] == [
        (0, "tensor"), (1, "absent"), (2, "undefined"), (3, "typed_scalar"),
    ]
    assert abi["inputs"][2]["dtype_raw"] == "DT_UNDEFINED"
    assert abi["inputs"][2]["layout_raw"] == "NULL"
    assert vocabulary.native_abi_digest(abi) == digest
    assert vocabulary.native_abi_identity(abi) == {
        "native_operator": "Example", "native_abi_sha256": digest,
    }
    assert vocabulary.native_abi_from_slots("Example", abi["inputs"], abi["outputs"]) == abi

    incomplete = vocabulary.native_abi_from_slots(
        "Example", [*slots[:2], {"shape": [], "layout": "ND"}, slots[3]], outputs,
    )
    assert incomplete["status"] == "incomplete"
    assert incomplete["slot_count"] == {"inputs": 4, "outputs": 1}
    assert incomplete["issues"] == [{"slot": "inputs[2]", "reason": "missing_dtype"}]
    assert vocabulary.native_abi_digest(incomplete) is None


def test_partial_capture_reports_missing_and_unparsed_lanes():
    abi = vocabulary.native_abi_record(SimpleNamespace(kind="Example"))
    assert abi["status"] == "incomplete"
    assert abi["native_operator"] == "Example"
    assert abi["issues"] == [{"slot": "inputs", "reason": "missing_tensor_metadata"}]

    row = _capture("Relu", (), (((2, 64), "bf16", "ND"),))
    missing = signatures.observed_contract_diagnostic(row)
    assert missing["missing_fields"] == ["input_shapes"]
    row.event = SimpleNamespace(input_shapes="invalid dimensions")
    unparsed = signatures.observed_contract_diagnostic(row)
    assert unparsed["reason"] == "unparsed_tensor_shapes"
    assert unparsed["fields"] == ["input_shapes"]


def test_structure_carriers_snapshot_preserves_scope_and_binding():
    node = {
        "replica": 1, "stage": 0, "phase": "decode", "layer": 3, "block": "attention",
        "implementation": {"native_kinds": ("LayerNormV3",)},
    }
    subgraph = {"subgraph_id": "g", "node_ids": ("n",), "replica": 1, "stage": 0, "phase": "draft"}
    native_call = MappingProxyType({
        "node_id": "n", "call_id": "norm", "api": {"entry": "aclnnLayerNorm"},
        "kernels": [{"name": "LayerNormV3"}], "timing_owner": {"op_id": "norm"},
    })
    targets = vocabulary.StructureTargets(MappingProxyType({"n": node}), (subgraph,), (native_call,))

    node["layer"] = 4
    assert targets.members("g") == ["n"]
    assert targets.scope({"node_ids": ["n"]}) == {"n", "g"}
    assert targets.enclosing_scopes(["g"], ("replica", "layer", "block")) == {(1, 3, "attention")}
    assert targets.native_implementations["LayerNormV3"] == ["n"]
    description = targets.describe_implementation("LayerNormV3", ["n", "n"])
    assert description["declared_target_count"] == 1
    assert description["native_call"]["kernels"] == ["LayerNormV3"]
    assert description["native_call"]["timing_owner"] == {"op_id": "norm"}

    with pytest.raises(vocabulary.StructureTargetError, match="structure nodes keys must be plain strings"):
        vocabulary.StructureTargets({1: node}, ())
