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
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.checkpoint_reader import (
    TAG_ALIASES,
    TAG_SPEC_TABLE,
    ModelSlimQuantTag,
    _pick_category_majority_tag,
    checkpoint_obligation_ledger,
    deserialize_curated_entry,
    normalize_quant_tag_strict,
    read_modelslim_description_mapping,
    serialize_curated_entry,
)
from mindie_agent.sim.catalog.draft_spec import (
    SpeculativeExecutionContract,
    normalize_speculative_method,
)
from mindie_agent.sim.catalog.quant import parse_quant_recipe, resolve_auto_va_quant
from mindie_agent.sim.ir import SourceObligationEntry, StepBoundary, derive_source_obligation_ledger
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.checkpoint import AuxiliaryParamObligation
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonNull


def test_canonical_tags_preserve_aliases_and_layer_majorities() -> None:
    for tag in TAG_SPEC_TABLE:
        assert normalize_quant_tag_strict(tag) is ModelSlimQuantTag(tag)
    for raw, canonical in TAG_ALIASES.items():
        expected = ModelSlimQuantTag(canonical)
        assert normalize_quant_tag_strict(raw) is expected
        assert normalize_quant_tag_strict(f" {raw.lower().replace('_', '-')} ") is expected
        assert _pick_category_majority_tag([raw] * 4) == expected
    assert _pick_category_majority_tag(["INT8", "W8A8", "FLOAT", "BF16"]) == "W8A8"
    with pytest.raises(ModelingError, match="unknown_checkpoint_quant_tag"):
        _pick_category_majority_tag(["unsupported"] * 4)


def test_inv_plan_identity_tracks_layer_indexed_bias() -> None:
    weights = {
        "model.layers.0.self_attn.q_proj.weight": "W8A8",
        "model.layers.1.self_attn.q_proj.weight": "W8A8",
    }
    first = read_modelslim_description_mapping({**weights, "model.layers.0.input_layernorm.bias": "FLOAT"})
    second = read_modelslim_description_mapping({**weights, "model.layers.1.input_layernorm.bias": "FLOAT"})

    assert first.auxiliary_buffers == second.auxiliary_buffers == ("bias", "weight")
    assert first.auxiliary_obligations == (
        AuxiliaryParamObligation("target", "model.layers.*.input_layernorm", "bias", "FLOAT", (0,)),
    )
    assert first != second
    assert first.to_dict() != second.to_dict()
    assert first.digest() != second.digest()
    first_ledger = checkpoint_obligation_ledger(first)
    second_ledger = checkpoint_obligation_ledger(second)
    assert first_ledger != second_ledger
    assert first_ledger.canonical_sha256 != second_ledger.canonical_sha256

    no_aux = read_modelslim_description_mapping(weights)
    assert "auxiliary_obligations" not in no_aux.to_dict()
    assert "auxiliary_obligations" not in serialize_curated_entry(no_aux)
    restored, _ = deserialize_curated_entry(first.checkpoint_id, serialize_curated_entry(first))
    assert restored.digest() == first.digest()


def test_inv_plan_identity_distinguishes_fa_scale_parameters_in_one_layer() -> None:
    module = "model.layers.0.self_attn"
    weights = {f"{module}.q_proj.weight": "W8A8"}
    first = read_modelslim_description_mapping({**weights, f"{module}.fa_q.scale": "C8"})
    second = read_modelslim_description_mapping({**weights, f"{module}.fa_k.scale": "C8"})

    assert first.cache_rule == second.cache_rule
    assert first.auxiliary_obligations == (
        AuxiliaryParamObligation("target", "model.layers.*.self_attn", "fa_q.scale", "C8", (0,)),
    )
    assert second.auxiliary_obligations == (
        AuxiliaryParamObligation("target", "model.layers.*.self_attn", "fa_k.scale", "C8", (0,)),
    )
    assert first != second
    assert checkpoint_obligation_ledger(first) != checkpoint_obligation_ledger(second)


def test_source_obligation_ledger_expands_exact_expert_coordinates() -> None:
    tensors = {
        "model.layers.0.mlp.experts.1.down_proj.weight_scale": "W8A8",
        "model.layers.0.mlp.experts.2.down_proj.weight_scale": "W8A8",
        "model.layers.1.mlp.experts.2.down_proj.weight_scale": "W8A8",
        "model.layers.0.mlp.experts.1.down_proj.weight": "FLOAT",
        "model.layers.0.mlp.experts.2.down_proj.weight": "FLOAT",
        "model.layers.1.mlp.experts.1.down_proj.weight": "W8A8",
        "model.layers.1.mlp.experts.2.down_proj.weight": "W8A8",
    }
    qmap = read_modelslim_description_mapping(tensors)
    assert len(qmap.layer_exceptions) == 1
    role = "model.layers.*.mlp.experts.*.down_proj"
    assert qmap.auxiliary_obligations == (
        AuxiliaryParamObligation("target", role, "weight_scale", "W8A8", (0,), (1, 2)),
        AuxiliaryParamObligation("target", role, "weight_scale", "W8A8", (1,), (2,)),
    )
    boundary = StepBoundary("decode", 1, 128, 1, "model")
    ledger = checkpoint_obligation_ledger(qmap, boundary=Slot.of(boundary))
    assert ledger.boundary == boundary
    assert ledger == checkpoint_obligation_ledger(
        read_modelslim_description_mapping(dict(reversed(tuple(tensors.items())))), boundary=Slot.of(boundary),
    )
    expected = (
        SourceObligationEntry("target", Slot.of(0), Slot.of(1), role, "weight_scale", "scale", "W8A8"),
        SourceObligationEntry("target", Slot.of(0), Slot.of(2), role, "weight_scale", "scale", "W8A8"),
        SourceObligationEntry("target", Slot.of(1), Slot.of(2), role, "weight_scale", "scale", "W8A8"),
        SourceObligationEntry("target", Slot.of(0), Slot.of(1), role, "weight", "weight", "FLOAT"),
        SourceObligationEntry("target", Slot.of(0), Slot.of(2), role, "weight", "weight", "FLOAT"),
        SourceObligationEntry("target", Slot.of(1), Slot.of(1), role, "weight", "weight", "W8A8"),
        SourceObligationEntry("target", Slot.of(1), Slot.of(2), role, "weight", "weight", "W8A8"),
    )
    assert ledger.is_conserved(expected)


def test_source_obligation_ledger_checks_multiset_and_state_versions() -> None:
    weight = SourceObligationEntry("target", Slot.of(0), EMPTY_SLOT, "q_proj", "weight", "weight", "W8A8")
    bias = replace(weight, suffix="bias", kind="bias", raw_tag="FLOAT")
    write = SourceObligationEntry("target", Slot.of(0), EMPTY_SLOT, "kv_cache", "key", "kv_state_write", "BF16", (2, 3))
    boundary = StepBoundary("decode", 1, 128, 1, "model", ("logits",))
    ledger = derive_source_obligation_ledger("example", boundary, (weight, bias), state_writes=(write,))

    assert ledger == derive_source_obligation_ledger("example", boundary, (bias, weight), state_writes=(write,))
    assert ledger.is_conserved((write, weight, bias))
    assert ledger.verify_bijection((write, weight, weight, weight)) == ((bias,), (weight, weight))
    assert not ledger.is_conserved((weight, bias))
    later_write = replace(write, version_transition=(3, 4))
    assert ledger.verify_bijection((weight, bias, later_write)) == ((write,), (later_write,))
    later_ledger = derive_source_obligation_ledger("example", boundary, (weight, bias), state_writes=(later_write,))
    assert later_ledger.canonical_sha256 != ledger.canonical_sha256


@pytest.mark.parametrize("key_dtype", ["bf16", "fp8_e4m3"])
def test_a5_auto_quant_matches_pooled_gqa_key_and_cache_dtype(key_dtype):
    model = replace(
        load_model("qwen3.8-flash-next"), activation_dtype=key_dtype, weight_dtype="fp8_e4m3",
    )
    assert resolve_auto_va_quant(model, "Ascend950DT_9582") == (
        "mxfp8_mxfp4", key_dtype, key_dtype,
    )


@pytest.mark.parametrize(("model_name", "kv_dtype"), [
    ("step-5-preview", "bf16"),
    ("deepseek-v3.2", "fp8_e4m3"),
])
def test_a5_auto_quant_retains_fp8_for_quantizing_index_writers(model_name, kv_dtype):
    model = load_model(model_name)
    _, resolved_kv_dtype, index_dtype = resolve_auto_va_quant(model, "Ascend950DT_9582")
    assert (resolved_kv_dtype, index_dtype) == (kv_dtype, "fp8_e4m3")


@pytest.mark.parametrize(
    ("name", "dtypes", "byte_widths", "family"),
    [
        ("w4a4", ("int4", "int4", "bf16"), (0.5, 0.5, 2), "int"),
        ("w4a16", ("int4", "bf16", "bf16"), (0.5, 2, 2), "int"),
        ("w8a16", ("int8", "bf16", "bf16"), (1, 2, 2), "int"),
        ("w8a8", ("int8", "int8", "bf16"), (1, 1, 2), "int"),
        ("w8a8c8", ("int8", "int8", "int8"), (1, 1, 1), "int"),
        ("w4a8", ("int4", "int8", "bf16"), (0.5, 1, 2), "int"),
        ("w4a8c8_dynamic", ("int4", "int8", "int8"), (0.5, 1, 1), "int"),
        ("bf16", ("bf16", "bf16", "bf16"), (2, 2, 2), "float"),
        ("fp16", ("fp16", "fp16", "fp16"), (2, 2, 2), "float"),
        ("fp32", ("fp32", "fp32", "fp32"), (4, 4, 4), "float"),
        ("fp8", ("fp8_e4m3", "fp8_e4m3", "bf16"), (1, 1, 2), "fp8"),
        ("w8a8c8_mxfp8", ("fp8_e4m3", "fp8_e4m3", "int8"), (1, 1, 1), "mxfp8"),
    ],
)
def test_parse_quant_recipe(name, dtypes, byte_widths, family):
    recipe = parse_quant_recipe(name)
    assert (recipe.weight_dtype, recipe.activation_dtype, recipe.kv_dtype) == dtypes
    assert (recipe.weight_bytes, recipe.activation_bytes, recipe.kv_bytes) == byte_widths
    assert recipe.numeric_family == family


@pytest.mark.parametrize(("name", "projection"), [
    ("w8a8c8_static", "w8a8_static"),
    ("w4a4_laos", "w4a4"),
    ("w4a8_int8", "w4a8"),
    ("fp8_dynamic", "fp8"),
    ("w8a8_mxfp8", "mxfp8"),
    ("w4a4_mxfp4", "w4a4_mxfp4"),
    ("mxfp8", "mxfp8"),
    ("mxfp4", "mxfp4"),
    ("mxfp8_mxfp4", "mxfp8_mxfp4"),
    ("mxfp4_routed_only", "mxfp4_routed_only"),
    ("mxfp4_all", "mxfp4_all"),
])
def test_recipe_projection(name, projection):
    assert parse_quant_recipe(name).projection_preset == projection


@pytest.mark.parametrize(("name", "error"), [
    ("w4a", "quantization_preset_unknown"),
    ("w04a8", "quantization_preset_unknown"),
    ("w7a8", "quantization_recipe_unsupported"),
    ("w8a4", "quantization_recipe_unsupported"),
    ("w4a4_static", "quantization_recipe_unsupported"),
    ("w8a8c4", "quantization_recipe_unsupported"),
    ("fp8_mxfp8", "quantization_preset_unknown"),
])
def test_reject_invalid_recipe(name, error):
    with pytest.raises(ValueError, match=f"^{error}:{name}$"):
        parse_quant_recipe(name)


@pytest.mark.parametrize("hardware", ["Ascend910_9392", "Ascend910B4"])
@pytest.mark.parametrize("name", ["fp8", "mxfp8", "mxfp4"])
def test_reject_unsupported_float_quantization(hardware, name):
    with pytest.raises(ValueError, match=f"^quant_unsupported_on_hardware:{hardware}:{name}$"):
        parse_quant_recipe(name, hardware=hardware)


@pytest.mark.parametrize(("raw", "canonical"), [
    ("qwen3_5_mtp", "mtp"),
    ("deepseek_mtp", "mtp"),
    ("future_arch_mtp", "mtp"),
    ("dflash2", "dflash2"),
    ("dflash_2", "dflash2"),
    ("future_arch_dflash", "dflash"),
    ("foo_eagle3", "eagle3"),
    ("foo_eagle", "eagle"),
    ("ngram_gpu", "ngram"),
    ("prompt_lookup", "ngram"),
    (JsonNull.NULL, None),
    ("", None),
    ("off", None),
    ("none", None),
])
def test_normalize_speculative_method(raw, canonical):
    assert normalize_speculative_method(raw) == (EMPTY_SLOT if canonical is None else Slot.of(canonical))


def test_reject_unsupported_speculative_method():
    with pytest.raises(ValueError, match="^speculative_method_unsupported:unknown$"):
        normalize_speculative_method("unknown")


def test_execution_contract_normalizes_mtp_family():
    contract = SpeculativeExecutionContract(
        archetype="mtp", spec_method="qwen3_5_mtp", num_speculative_tokens=1,
        requires_draft_spec=True, neural_draft_forwards=1,
    )
    assert (contract.spec_method, contract.archetype) == ("mtp", "mtp")
