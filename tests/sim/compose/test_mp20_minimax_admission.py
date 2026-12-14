# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MiniMax admission through the shipping composer and the canonical spine."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.loading import resolve_catalog_alias
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.conservation import FullComponentStepBoundary
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.model_catalog import CATALOG, CONFIG_DIR, load_model
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import decode_json_object
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

_SKU = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_TEXT_STEP = StepRequest("decode", context=16, scope="model", admission_mode=_PROBE)
_OPTIONS = {"layers": 1, "quant": "bf16", "prompt_tokens": 16, "output_tokens": 2}


@pytest.fixture(scope="module", params=("minimax-m3", "minimax-m3.1"))
def text_case(request):
    return compose_case(request.param, _SKU, options=_OPTIONS)


def test_m31_is_an_alias_of_the_same_sealed_model():
    assert "minimax-m3.1" not in CATALOG
    assert resolve_catalog_alias("minimax-m3.1") == "minimax-m3.1-flash"
    assert load_model("minimax-m3.1") is load_model("minimax-m3.1-flash")


def test_minimax_text_is_admitted_before_compose_validation(text_case):
    assert text_case.model.language_model_only is True
    assert text_case.model.coverage.status == "complete"
    assert text_case.model.auxiliary.value.include_vision_weights is False
    spine = CanonicalOriginSpine(text_case)
    spine.resolve_environment(_TEXT_STEP)
    spine.resolve_environment(replace(_TEXT_STEP, media_tokens_per_sequence=Slot.of(0)))


@pytest.mark.parametrize("media_tokens", [256, 1024], ids=["image", "video"])
def test_minimax_text_case_rejects_visual_tokens(text_case, media_tokens):
    request = replace(_TEXT_STEP, media_tokens_per_sequence=Slot.of(media_tokens))
    with pytest.raises(ModelingError, match="model_language_only_rejects_visual_media"):
        CanonicalOriginSpine(text_case).resolve_environment(request)


def test_minimax_text_case_rejects_marked_media_and_encoder_work(text_case):
    spine = CanonicalOriginSpine(text_case)
    view = RequestView.create("req-0", 1, 16, True, "decode", media_encoded=True)
    for request in (
        replace(_TEXT_STEP, requests=(view,)),
        replace(_TEXT_STEP, requests_by_replica=((0, (view,)),)),
        replace(_TEXT_STEP, phase="vision_encode"),
    ):
        with pytest.raises(ModelingError, match="model_language_only_rejects_visual_media"):
            spine.resolve_environment(request)
    with pytest.raises(ModelingError, match="model_language_only_rejects_visual_media"):
        spine.resolve_invocation(_TEXT_STEP, boundary=FullComponentStepBoundary(component="vision_encoder"))


def test_unscoped_minimax_rejects_real_visual_workload(text_case):
    request, = text_case.workload.requests
    workload = replace(text_case.workload, requests=(
        replace(request, media_tokens=1, text_prompt_tokens=request.prompt_tokens - 1),
    ))
    runtime = replace(
        text_case.runtime,
        stack_context=replace(text_case.runtime.stack_context, language_model_only=False),
    )
    source_model = load_model(text_case.model.name)
    unscoped = replace(
        text_case,
        model=replace(
            text_case.model,
            language_model_only=source_model.language_model_only,
            coverage=source_model.coverage,
        ),
        runtime=runtime,
    )
    CanonicalOriginSpine(unscoped).resolve_environment(_TEXT_STEP)
    with pytest.raises(ModelingError, match="model_vision_unmodeled"):
        CanonicalOriginSpine(replace(unscoped, workload=workload)).resolve_environment(_TEXT_STEP)


@pytest.mark.parametrize("key", ["minimax-m2", "minimax-m2.5", "minimax-m2.7"])
def test_m2_checkpoints_bind_norm_rope_router_and_target_scope(key):
    model = load_model(key)
    assert model.coverage.status == "complete"
    facts = dict(model.catalog_facts)
    assert facts["qk_norm_scope"] == "full_hidden"
    assert facts["checkpoint_mtp"] == {"enabled": True, "modules": 3, "transformer_layers_per_module": 1}
    assert model.layers == model.body_layers == 62
    assert facts["num_nextn_predict_layers"] == 0
    assert not model.auxiliary.present
    for layer in model.layer_plans:
        assert layer.qk_norm
        assert (layer.qk_rope_head_dim, layer.qk_nope_head_dim) == (64, 64)
        assert layer.router_mode == "sigmoid"
        assert layer.router_noaux_tc and layer.router_norm_topk and layer.router_dtype == "fp32"
    case = compose_case(key, _SKU, options={**_OPTIONS, "tp": 2, "ep": 2})
    invocation = CanonicalOriginSpine(case).resolve_invocation(_TEXT_STEP)
    assert any(node.op_id.endswith(".qk_stats_allreduce")
               for _, nodes in invocation.logical_graph.nodes_by_rank for node in nodes)


def test_m2_distinguishes_disabled_checkpoint_mtp_and_routing_bias():
    config = decode_json_object((CONFIG_DIR / "minimax-m2.json").read_text(encoding="utf-8"))
    model = build_model_spec("minimax-m2", {**config, "use_mtp": False, "use_routing_bias": False})
    assert dict(model.catalog_facts)["checkpoint_mtp"] == {
        "enabled": False, "modules": 3, "transformer_layers_per_module": 1,
    }
    assert all(not layer.router_noaux_tc for layer in model.layer_plans)
    with pytest.raises(ModelingError, match="model_config_minimax_qk_norm_type_unsupported"):
        build_model_spec("minimax-m2", {**config, "qk_norm_type": "per_head"})
