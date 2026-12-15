# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise capture evidence at the Wave 5C2 reconciliation boundary."""

import csv
import json
from collections.abc import Mapping
from dataclasses import asdict, replace

import pytest
from mindie_agent.contracts.reconciliation import RaggedRowGeometryWitness
from mindie_agent.core.io import sha256_file
from mindie_agent.integrations.reconciliation_bridge import (
    default_capture_prediction_api,
    install_reconciliation_runtime,
)
from mindie_agent.sim.observations.captures import CaptureCaseMetadata, load_capture_cases
from mindie_agent.sim.reconciliation import ruler
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


@pytest.fixture
def evaluate_capture():
    with ruler.use_reconciliation_runtime(None):
        install_reconciliation_runtime()
        yield ruler.evaluate_capture_case


def _capture(tmp_path, *, padded=3, inside=(), outside=()):
    path = tmp_path / "kernel_details_rank0.csv"
    rows = [
        *((name, "", "") for name in outside),
        ("_prepare_pos_seq_lens_kernel", "3", ""),
        ("Embedding", "16,8;3", "3,8"),
        ("RmsNorm", f"{padded},8", f"{padded},8"),
        *((name, "", "") for name in inside),
        ("FusedInferAttentionScore", "", ""),
        ("SwiGlu", "", ""),
        ("MatMulV3", "3,8;8,16", "3,16"),
        ("_post_update_kernel", "", ""),
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Name", "Type", "Task Type", "Task Start Time(us)", "Duration(us)",
                         "Input Shapes", "Input Dtypes", "Output Shapes"))
        for index, (name, inputs, outputs) in enumerate(rows):
            writer.writerow((name, name, "AI_VECTOR_CORE", index, 0.5, inputs, "BF16;INT32", outputs))
    case = CaptureCaseMetadata(
        "archive_case", path, model_key="qwen3-8b", num_layers=1, ep=1,
        hardware=_A5, execution_slice="aclgraph_piecewise", prompt_tokens=128, output_tokens=32,
    )
    return case, {"kernel_csvs": [{"file": path.name, "sha256": sha256_file(path)}]}


def _write_metadata(case, metadata):
    case.csv_path.with_name("capture_meta.json").write_text(json.dumps(metadata), encoding="utf-8")


class _RecordingPrediction:
    def __init__(self):
        self._api = default_capture_prediction_api()
        self.options: list[dict[str, ruler.CaptureOption]] = []
        self.requests: list[StepRequest] = []

    def compose_case(self, model: str, hardware: str, *, options: Mapping[str, ruler.CaptureOption]) -> Case:
        self.options.append(dict(options))
        return self._api.compose_case(model, hardware, options=options)

    def evaluate_step(self, case: Case, request: StepRequest, /):
        self.requests.append(request)
        return self._api.evaluate_step(case, request)


@pytest.mark.parametrize(("label", "model"), (
    ("qwen35_27b_bf16", "qwen3.5-27b"),
    ("qwen35-27b-bf16", "qwen3.5-27b"),
    ("Qwen3.5-27B-BF16-GDN", "qwen3.5-27b"),
    ("qwen36-27b-bf16", "qwen3.6-27b"),
    ("qwen38_27b_bf16", "qwen3.8-27b"),
    ("qwen35-35b-bf16", "qwen3.5-35b-a3b"),
))
def test_archive_resolves_qwen_checkpoint_labels(tmp_path, label, model):
    folder = tmp_path / "wave14" / label
    folder.mkdir(parents=True)
    case, metadata = _capture(folder)
    _write_metadata(case, {**metadata, "model": label})
    capture, = load_capture_cases(tmp_path)
    assert capture.model_key == model


@pytest.mark.parametrize(("case_id", "flags", "level"), (
    ("plain_mc2", {"enable_fused_mc2": 1}, 1),
    ("plain_mc2", {"additional_config": {"enable_fused_mc2": 1}}, 1),
    ("plain_mc2", {"serve_argv": ["--additional-config", '{"enable_fused_mc2": 1}']}, 1),
    ("plain_mc2", {"features": {"fused_mc2": True}}, 1),
    ("plain_mc2", {"features": {"mc2_variant": "fused_mc2_full_decode"}}, 1),
    ("a3_223_fused_mc2_full_decode", {}, 1),
    ("a3_223_fused_mc2_full_decode", {"enable_fused_mc2": 0}, 0),
    ("a3_223_no_fused_mc2_full_decode", {}, None),
    ("plain_mc2", {"features": {"mc2": True}}, None),
    ("plain_mc2", {"features": {"mc2_variant": {"fused_mc2": False}}}, None),
))
def test_only_explicit_fused_mc2_reaches_composition(tmp_path, evaluate_capture, case_id, flags, level):
    folder = tmp_path / "archive"
    folder.mkdir()
    case, metadata = _capture(folder, inside=("DispatchFFNCombineBF16",))
    case = replace(case, case_id=case_id, model_key="qwen3-30b-a3b", hardware=_A3, tp=2, ep=2)
    _write_metadata(case, {**metadata, **flags})
    prediction = _RecordingPrediction()
    evaluation = evaluate_capture(case, prediction_api=prediction)
    assert evaluation.report is not None, evaluation.reason
    options, = prediction.options
    assert options.get("enable_fused_mc2") == level


@pytest.mark.parametrize("bound", (False, True))
def test_padded_glm_kda_decode_has_live_seed_slots(tmp_path, evaluate_capture, bound):
    case, metadata = _capture(tmp_path, padded=4)
    case = replace(case, model_key="glm-5.3-flash", quant="mxfp8")
    if bound:
        ids = ("req_0", "req_1", "req_2")
        geometry = RaggedRowGeometryWitness(
            ids, 3, 4, "piecewise:4", (*ids, None), (0, 1, 2, 3, 4),
            (128, 128, 128, 0), (True, True, True, False), (1, 1, 1), 1,
        )
        row = metadata["kernel_csvs"][0]
        row["active_batch_size"] = 3
        metadata["ragged_row_geometry"] = [
            dict(asdict(geometry), rank=0, capture_sha256=row["sha256"], step_index=0),
        ]
    _write_metadata(case, metadata)
    prediction = _RecordingPrediction()
    evaluation = evaluate_capture(case, prediction_api=prediction)
    assert evaluation.report is not None, evaluation.reason
    assert evaluation.selection.observed_query_tokens == 4
    request, = prediction.requests
    assert request.padded_tokens == 4
    assert [view.state_slot.value for view in request.requests] == [0, 1, 2]


@pytest.mark.parametrize("selected_rank", (False, True))
def test_only_selected_csv_active_batch_declaration_requires_geometry(tmp_path, evaluate_capture, selected_rank):
    case, metadata = _capture(tmp_path, padded=4)
    record = metadata["kernel_csvs"][0]
    if selected_rank:
        record["active_batch_size"] = 3
    else:
        metadata["kernel_csvs"].append({"file": "kernel_details_rank1.csv", "active_batch_size": 3})
    _write_metadata(case, metadata)
    evaluation = evaluate_capture(case, prediction_api=default_capture_prediction_api())
    if selected_rank:
        assert evaluation.report is None
        assert evaluation.reason == "missing_profiled_row_geometry_evidence"
    else:
        assert evaluation.report is not None, evaluation.reason


def test_ep1_capture_ignores_server_force_eplb_default(tmp_path, evaluate_capture):
    case, metadata = _capture(tmp_path)
    case = replace(case, model_key="qwen3-30b-a3b", tp=2, quant="bf16")
    _write_metadata(case, {**metadata, "additional_config": {"enable_force_eplb": True}})
    pred_api = default_capture_prediction_api()
    with pytest.raises(ModelingError, match="force_eplb_requires_compatible_communicator"):
        pred_api.compose_case(case.model_key, _A5, options={"tp": 2, "ep": 1, "enable_force_eplb": True})
    evaluation = evaluate_capture(case, prediction_api=pred_api)
    assert evaluation.report is not None, evaluation.reason


@pytest.mark.parametrize(("hardware", "inside", "outside", "expected"), (
    (_A5, ("DynamicMxQuant",), (), "mxfp8"),
    (_A5, (), ("DynamicMxQuant",), "fp8"),
    (_A5, ("DynamicQuantV2",), (), "fp8"),
    (_A3, ("DynamicMxQuant",), (), "fp8"),
))
def test_fp8_capture_requires_a5_mx_kernel_in_selected_rows(
    tmp_path, evaluate_capture, hardware, inside, outside, expected,
):
    case, metadata = _capture(tmp_path, inside=inside, outside=outside)
    case = replace(case, model_key="deepseek-v3.2", quant="FP8", hardware=hardware)
    _write_metadata(case, metadata)
    prediction = _RecordingPrediction()
    evaluation = evaluate_capture(case, prediction_api=prediction)
    options, = prediction.options
    assert options["quant"] == expected
    if expected == "mxfp8":
        assert evaluation.report is not None, evaluation.reason
