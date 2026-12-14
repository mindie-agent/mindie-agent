# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise capture receipts through catalog scaling and reconciliation composition."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import cast

import pytest
from mindie_agent.integrations.reconciliation_bridge import install_reconciliation_runtime
from mindie_agent.sim import api
from mindie_agent.sim.model_catalog import customize_model_spec, load_model
from mindie_agent.sim.observations.captures import CaptureCaseMetadata, read_capture_profile
from mindie_agent.sim.reconciliation import ruler
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest

_LAYERS = 4
_EXPERTS = 256
_REDUCED_EXPERTS = 32
_DENSE_PREFIX = 1


@pytest.mark.parametrize(("document", "expected"), (
    ({"scaling_receipt": {"scaled_first_k_dense_replace": 0, "scaled_experts": 0},
      "scaling": {"scaled_first_k_dense_replace": _DENSE_PREFIX},
      "enable_force_eplb": False}, (0, 0, None, None, False)),
    ({"scaling": {"orig_experts": _EXPERTS, "hf_overrides": {
        "num_hidden_layers": _LAYERS, "first_k_dense_replace": _DENSE_PREFIX, "num_experts": _REDUCED_EXPERTS,
    }}, "additional_config": {"enable_force_eplb": True}}, (_DENSE_PREFIX, _REDUCED_EXPERTS, _EXPERTS, _LAYERS, True)),
    ({}, (None, None, None, None, None)),
))
def test_read_capture_scaling_profile(
    tmp_path: Path, document: dict[str, object], expected: tuple[int | bool | None, ...],
) -> None:
    path = tmp_path / "kernel_details.csv"
    path.write_text("Name,Type\n", encoding="utf-8")
    path.with_name("capture_meta.json").write_text(json.dumps(document), encoding="utf-8")
    profile = read_capture_profile(
        CaptureCaseMetadata("capture", path), path, archived_options=document.get("additional_config"),
    )
    assert (profile.first_k_dense_replace, profile.scaled_experts, profile.orig_experts,
            profile.scaled_layers, profile.force_eplb) == expected


@pytest.mark.parametrize("prefix", (0, _DENSE_PREFIX, _LAYERS))
def test_customize_dense_prefix_preserves_layer_ownership(prefix: int) -> None:
    base = load_model("deepseek-v3.2")
    model = customize_model_spec(base, layers=_LAYERS, first_k_dense_replace=prefix, n_routed_experts=_REDUCED_EXPERTS)
    assert tuple(p.ffn for p in model.layer_plans) == ("dense",) * prefix + ("moe",) * (_LAYERS - prefix)
    for plan, original in zip(model.layer_plans, base.layer_plans[:_LAYERS], strict=True):
        assert (plan.index, plan.attention, plan.kv_owner_layer_id, plan.index_k_owner_layer_id) == (
            original.index, original.attention, original.kv_owner_layer_id, original.index_k_owner_layer_id,
        )
        assert plan.num_experts == (_REDUCED_EXPERTS if plan.ffn == "moe" else 0)
        if plan.ffn == "moe":
            assert (plan.top_k, plan.moe_intermediate_size, plan.num_shared_experts) == (
                base.top_k, base.moe_intermediate_size, base.num_shared_experts,
            )
        else:
            assert plan.intermediate_size == base.intermediate_size
    assert dict(model.catalog_facts)["ffn_types"] == {
        kind: count for kind, count in (("dense", prefix), ("moe", _LAYERS - prefix)) if count
    }


@pytest.mark.parametrize("prefix", (-1, _LAYERS + 1))
def test_dense_prefix_is_validated_against_scaled_layers(prefix: int) -> None:
    with pytest.raises(ModelingError, match="customize_model_spec_first_k_dense_replace_invalid"):
        customize_model_spec("deepseek-v3.2", layers=_LAYERS, first_k_dense_replace=prefix)
    with pytest.raises(ModelingError, match="customize_model_spec_first_k_dense_replace_invalid"):
        api.compose_case({"catalog_key": "deepseek-v3.2", "layers": _LAYERS, "first_k_dense_replace": prefix}, "a3",
                         options={"tp": 1, "dp": 1, "ep": 1, "pp": 1})


@pytest.mark.parametrize(("layers", "scaled_experts", "reason"), (
    (_LAYERS, _EXPERTS, None), (_LAYERS, _REDUCED_EXPERTS, None), (_DENSE_PREFIX + 1, _REDUCED_EXPERTS, None),
    (_LAYERS, _EXPERTS + 1, "invalid_scaled_experts"),
))
def test_reconciliation_composes_capture_ffn_and_expert_geometry(
    tmp_path: Path, layers: int, scaled_experts: int, reason: str | None,
) -> None:
    path = tmp_path / "kernel_details.csv"
    ops = (
        (("Embedding", "16,8;2", "2,8"),)
        + (("RmsNorm", "2,8", "2,8"), ("FusedInferAttentionScore", "", ""), ("SwiGlu", "", "")) * layers
        + (("MatMulV3", "2,8;8,16", "2,16"),)
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("Name", "Type", "Task Type", "Task Start Time(us)", "Duration(us)",
                         "Input Shapes", "Input Dtypes", "Output Shapes", "Iteration ID", "Phase"))
        for index, (name, inputs, output) in enumerate(ops):
            writer.writerow((name, name, "AI_VECTOR_CORE", index, 0.5, inputs, "BF16;INT32", output, 0, "decode"))
    path.with_name("capture_meta.json").write_text(json.dumps({
        "profiled_requests": [{"usage": {"prompt_tokens": 128, "completion_tokens": 32}}],
        "scaling_receipt": {"scaled_layers": layers, "scaled_first_k_dense_replace": _DENSE_PREFIX,
                            "orig_experts": _EXPERTS, "scaled_experts": scaled_experts},
        "additional_config": {"enable_force_eplb": True},
    }), encoding="utf-8")
    metadata = CaptureCaseMetadata(
        "capture", path, model_key="deepseek-v3.2", dp=2, tp=2, ep=4, quant="w4a8",
        hardware="Ascend910_9362", execution_slice="eager",
    )

    class CheckComposedCase:
        compose_case = staticmethod(api.compose_case)

        @staticmethod
        def evaluate_step(case: Case, request: StepRequest, /) -> ruler.CaptureStepEvaluation:
            assert tuple(plan.ffn for plan in case.model.layer_plans) == (
                ("dense",) * _DENSE_PREFIX + ("moe",) * (layers - _DENSE_PREFIX)
            )
            assert case.model.num_experts == scaled_experts
            assert case.runtime.sharding_overrides.force_eplb_mode == "dp_ep"
            return cast(ruler.CaptureStepEvaluation, api.evaluate_step(case, request))

    with ruler.use_reconciliation_runtime(None):
        install_reconciliation_runtime()
        evaluation = ruler.evaluate_capture_case(metadata, prediction_api=CheckComposedCase())
    assert evaluation.reason == reason
    assert (evaluation.report is not None) == (reason is None)
