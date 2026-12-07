# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Round-1 P0/P1 review closure for the retained A5 clean-core physics core.

Each test pins one exact finding from the Round-1 review: removed SLA symbols,
timeout propagation, descriptor/lowering gaps, source-binding honesty, batched
GEMM geometry, directional transfer bytes, exact ABI agreement, cell workload
conversion, evidence path normalization and pinned-source resolution.
"""
from __future__ import annotations

import cProfile
import importlib
import json
import shutil
import subprocess
from pathlib import Path
from pathlib import Path as _ArchivePath

import pytest
import pytest as _archive_pytest
from mindie_agent.profiler.abi import native_abi_model as abi
from mindie_agent.profiler.abi.native_abi_model import _gemm_geometry, build_plan
from mindie_agent.profiler.sim_export.sim_native_bridge import _canonical_result

ROOT = Path(__file__).resolve().parents[2]
STRUCT = ROOT / "examples" / "structure"


def _tensor(shape, dtype, role):
    return {"shape": list(shape), "dtype": dtype, "layout": "ND", "role": role}


def _invocation(x1, x2, out, *, attrs=None, version=None, entry="aclnnMatmul"):
    return {
        "api": {"namespace": "aclnn", "entry": entry, "aclnn_symbol": entry},
        "version": dict(version or {}),
        "tensors": {"x1": _tensor(x1, "bf16", "input"),
                    "x2": _tensor(x2, "bf16", "weight"),
                    "out": _tensor(out, "bf16", "output")},
        "attrs": dict(attrs or {}),
    }


def _plan(x1, x2, out, *, attrs=None, version=None):
    plan, gap = build_plan(_invocation(x1, x2, out, attrs=attrs, version=version))
    assert gap is None, gap
    return plan






# --------------------------------------------------------------- finding 3
@pytest.mark.parametrize("tensor", [
    {"dtype": "bf16", "role": "weight"},
    {"shape": [4, 8], "dtype": "not_a_dtype", "role": "weight"},
])
def test_incomplete_tensor_descriptors_never_become_zero_work(tensor):
    invocation = _invocation([2, 4], [4, 8], [2, 8])
    invocation["tensors"]["x2"] = tensor
    plan, reason = build_plan(invocation)
    assert plan is None
    assert reason.startswith("t12_invocation_unavailable:tensor_descriptor_incomplete:")


def test_missing_descriptor_does_not_construct_an_opspec():
    invocation = _invocation([2, 4], [4, 8], [2, 8])
    invocation["tensors"]["x1"] = {"role": "input", "dtype": "bf16", "layout": "ND"}

    profile = cProfile.Profile()
    plan, reason = profile.runcall(build_plan, invocation)
    assert all(entry.code != abi._op_spec.__code__ for entry in profile.getstats())
    assert plan is None
    assert reason.endswith("tensor_descriptor_incomplete:inputs:x1")


def test_incomplete_gemm_geometry_is_an_explicit_gap():
    plan, reason = build_plan(_invocation([2, 4], [4, 9], [2, 8]))
    assert plan is None
    assert reason == "t12_invocation_unavailable:gemm_geometry_incomplete"


# --------------------------------------------------------------- finding 4
def test_version_label_is_never_a_source_binding():
    plan = _plan([2, 4], [4, 8], [2, 8], version={
        "source": "caller-label",
        "image_id": "sha256:9e869e8148467296f56d1001b0dac4fea893c841ac7d0a03d4e824a233c2ffea",
    })
    payload = _canonical_result(plan, None, duration=None, execute=False).to_dict()
    assert payload["binding_bound"] is False
    assert payload["binding"]["typed"]["source"] is None
    assert payload["invocation"]["version"] == {
        "source": "caller-label",
        "image_id": "sha256:9e869e8148467296f56d1001b0dac4fea893c841ac7d0a03d4e824a233c2ffea",
    }
    assert len(payload["reasons"]) == 1
    assert payload["reasons"][0].startswith("attributable_source_reference_")
    assert payload["reasons"][0] in payload["binding"]["unresolved"]


# --------------------------------------------------------------- finding 5
def test_batched_gemm_keeps_every_leading_dimension():
    tensors = {
        "x1": _tensor([2, 4, 8], "bf16", "input"),
        "x2": _tensor([2, 8, 16], "bf16", "weight"),
        "out": _tensor([2, 4, 16], "bf16", "output"),
    }
    assert _gemm_geometry(tensors, {}) == (8, 8, 16)  # 2*4*8*16 = 1024 MACs
    assert 2 * 4 * 8 * 16 == 1024


def test_gemm_broadcasts_leading_batches_and_applies_transposes():
    broadcast = {
        "x1": _tensor([2, 1, 4, 8], "bf16", "input"),
        "x2": _tensor([1, 3, 8, 16], "bf16", "weight"),
        "out": _tensor([2, 3, 4, 16], "bf16", "output"),
    }
    assert _gemm_geometry(broadcast, {}) == (24, 8, 16)

    transposed = {
        "x1": _tensor([2, 8, 4], "bf16", "input"),
        "x2": _tensor([2, 16, 8], "bf16", "weight"),
        "out": _tensor([2, 4, 16], "bf16", "output"),
    }
    attrs = {"transpose_x1": True, "transpose_x2": True}
    assert _gemm_geometry(transposed, attrs) == (8, 8, 16)


def test_weight_scale_name_does_not_shadow_the_matrix_operand():
    tensors = {
        "x1": _tensor([2, 4, 8], "bf16", "input"),
        "x2": _tensor([2, 8, 16], "bf16", "weight"),
        "weight_scale": _tensor([64, 16, 2], "bf16", "scale"),
        "out": _tensor([2, 4, 16], "bf16", "output"),
    }
    assert _gemm_geometry(tensors, {}) == (8, 8, 16)


# --------------------------------------------------------------- finding 6
@pytest.mark.parametrize("dtype,width", [
    ("int8", 1), ("fp8_e4m3", 1), ("bf16", 2),
])
def test_matrix_flops_and_transfer_bytes_use_the_real_operand_format(dtype, width):
    plan = _plan_with_dtype(dtype)
    op = plan.ops[0]
    macs = 1 * 4 * 8
    assert op.matrix_flops == ((dtype, 2.0 * macs),)
    assert op.flops == sum(value for _, value in op.matrix_flops)
    assert op.mte2_bytes == float(4 * width + 4 * 8 * width)
    assert op.mte3_bytes == float(1 * 8 * 2)


def _plan_with_dtype(dtype):
    invocation = {
        "api": {"namespace": "aclnn", "entry": "aclnnMatmul",
                "aclnn_symbol": "aclnnMatmul"},
        "version": {},
        "tensors": {"x1": _tensor([1, 4], dtype, "input"),
                    "x2": _tensor([4, 8], dtype, "weight"),
                    "out": _tensor([1, 8], "bf16", "output")},
        "attrs": {},
    }
    plan, gap = build_plan(invocation)
    assert gap is None, gap
    return plan


def test_packed_widths_round_up_per_slot():
    assert abi._slot_bytes({"shape": [3], "dtype": "uint4"}) == 2   # ceil(1.5)
    assert abi._slot_bytes({"shape": [3], "dtype": "int4"}) == 2
    assert abi._slot_bytes({"shape": [3], "dtype": "fp4_e2m1"}) == 2
    assert abi._slot_bytes({"shape": [3], "dtype": "uint1"}) == 1   # ceil(0.375)
    assert abi._slot_bytes({"shape": [2], "dtype": "uint1"}) == 1   # ceil(0.25)


def test_unresolved_compute_format_is_a_gap_not_bf16():
    plan, reason = build_plan(_plan_input("uint4"))
    assert plan is None
    assert reason == "t12_invocation_unavailable:gemm_compute_dtype_unresolved"


def _plan_input(dtype):
    return {
        "api": {"namespace": "aclnn", "entry": "aclnnMatmul",
                "aclnn_symbol": "aclnnMatmul"},
        "version": {},
        "tensors": {"x1": _tensor([1, 4], dtype, "input"),
                    "x2": _tensor([4, 8], dtype, "weight"),
                    "out": _tensor([1, 8], "bf16", "output")},
        "attrs": {},
    }


# --------------------------------------------------------------- finding 7
def test_non_matrix_entries_stay_explicit_lowering_gaps():
    invocation = {
        "api": {"namespace": "aclnn", "entry": "aclnnAddRmsNorm",
                "aclnn_symbol": "aclnnAddRmsNorm"},
        "version": {},
        "tensors": {
            "x1": _tensor([2, 4], "bf16", "input"),
            "x2": _tensor([2, 4], "bf16", "input"),
            "gamma": _tensor([4], "bf16", "weight"),
            "y": _tensor([2, 4], "bf16", "output"),
            "rstd": _tensor([2, 1], "fp32", "output"),
            "x_out": _tensor([2, 4], "bf16", "output"),
        },
        "attrs": {},
    }
    plan, reason = build_plan(invocation)
    assert plan is None
    assert reason == ("t12_invocation_unavailable:canonical_lowering_missing:"
                      "aclnnAddRmsNorm")


def test_attention_geometry_gets_no_invented_vector_work():
    from mindie_agent.profiler.abi.op_api_registry import catalog_operator

    name = "aclnnFusedInferAttentionScoreV3"
    report = catalog_operator(name)
    assert report is not None
    specs = report["entry"]["c_abi_slots"]["slot_specs"]
    tensors = {}
    for direction in ("inputs", "outputs"):
        role = "output" if direction == "outputs" else "input"
        for spec in specs[direction]:
            tensors[str(spec["name"])] = _tensor([16, 8, 128], "bf16", role)
    plan, reason = build_plan({
        "api": {"namespace": "aclnn", "entry": name, "aclnn_symbol": name},
        "version": {}, "tensors": tensors, "attrs": {},
    })
    assert plan is None
    assert reason == (
        "t12_invocation_unavailable:canonical_lowering_missing:" + name)


# --------------------------------------------------------------- finding 8
def _request_for(plan, *, request_abi):
    return {
        "request_id": "req:abi",
        "t12_invocation": {
            "api": dict(plan.api), "version": dict(plan.version),
            "tensors": {name: dict(tensor) for name, tensor in plan.tensors.items()},
            "attrs": dict(plan.attrs), "conditions": dict(plan.conditions),
        },
        "abi": request_abi,
    }


def _actual_abi(plan):
    from mindie_agent.profiler.abi.native_tensor_abi import native_abi_from_slots
    inputs, outputs = plan.abi_slots()
    return native_abi_from_slots(plan.operator, inputs, outputs)


def test_equal_element_counts_do_not_certify_a_different_abi():
    from mindie_agent.integrations.profiler_adapter import _sim_export_services
    from mindie_agent.profiler.sim_export import use_sim_export_services
    from mindie_agent.profiler.sim_export.sim_bridge import predict_native_requests

    plan = _plan([2, 4, 8], [2, 8, 16], [2, 4, 16])
    actual = _actual_abi(plan)
    services = _sim_export_services()
    with use_sim_export_services(services):
        exact = predict_native_requests(
            [_request_for(plan, request_abi=dict(actual))],
            hardware="Ascend950DT_9582", phase="decode")["predictions"][0]
    assert exact["status"] == "modeled_work_only"
    assert exact["duration_ms"] is None
    assert exact["eligibility"]["capture_pairing"] is False
    assert exact["abi"]["digest_source"] == "declared_request_slots_lowered_by_selected_program"
    assert exact["abi"]["digest"] == actual["digest"]

    from mindie_agent.profiler.abi.native_tensor_abi import native_abi_from_slots
    substituted = native_abi_from_slots(
        plan.operator,
        [
            {"shape": [8, 2, 4], "dtype": "bf16", "layout": "ND"},
            {"shape": [8, 4, 8], "dtype": "bf16", "layout": "ND"},
        ],
        [{"shape": [8, 2, 8], "dtype": "bf16", "layout": "ND"}],
    )
    assert substituted["verified"] is True
    assert substituted["digest"] != actual["digest"]
    with use_sim_export_services(services):
        mismatch = predict_native_requests(
            [_request_for(plan, request_abi=substituted)],
            hardware="Ascend950DT_9582", phase="decode")["predictions"][0]
    assert mismatch["status"] == "modeled_work_only"
    assert mismatch["duration_ms"] is None
    assert mismatch["eligibility"]["capture_pairing"] is False
    assert mismatch["abi"]["digest"] == actual["digest"]




# --------------------------------------------------------------- finding 10
@_archive_pytest.mark.archive_integration
@_archive_pytest.mark.skipif(not (_ArchivePath(__file__).resolve().parents[2] / "data" / "observations").exists(), reason='stripped Tier-3 archive fixture: data/observations')
@pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(), reason="git checkout required",
)
def test_tracked_evidence_has_no_developer_local_path():
    forbidden = ("/" + "Volumes/", "/" + "Users/")
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "data/observations"], cwd=ROOT,
        capture_output=True, text=True)
    assert tracked.returncode == 0, tracked.stderr
    for name in filter(None, tracked.stdout.split("\0")):
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        assert not any(marker in text for marker in forbidden), path

    document = json.loads((
        ROOT / "data/observations/sources/arch22-physical-services"
        / "grouped-source-constraints.json").read_text(encoding="utf-8"))
    identity = document["producer_identity"]
    assert identity["repository"] == "mindie-agent/profiler"
    assert identity["relative_path"] == "examples/structure/summarize_grouped_micro_services.py"
    assert identity["source_sha256"] == identity["sha256"]
    assert "path" not in identity
    source = document["records"][0]["source_identity"]
    assert source["path"].startswith("capture://mindie-sim-data/")
    assert document["path_normalization"]["schema"] == "mindie-path-normalization/1"


@pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(), reason="git checkout required",
)
def test_repository_has_no_tracked_developer_paths():
    pattern = "|".join(("/" + "Volumes/", "/" + "Users/"))
    result = subprocess.run(
        ["git", "grep", "-l", "-E", pattern, "--", 'mindie_agent/profiler', "tests/profiler", "scripts/ci/profiler"],
        cwd=ROOT,
        capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    assert result.stdout.strip() == ""


# ------------------------------------------------------------ Round-2 P1 #1
def _structure_module(monkeypatch, name):
    monkeypatch.syspath_prepend(str(STRUCT))
    return importlib.import_module(name)


@_archive_pytest.mark.archive_integration
@_archive_pytest.mark.skipif(not (_ArchivePath(__file__).resolve().parents[2] / "examples" / "structure").exists(), reason='stripped Tier-3 archive fixture: examples/structure')
def test_localize_evidence_restores_registered_dsh_classification(
        monkeypatch, tmp_path):
    capture = tmp_path / "captures"
    monkeypatch.setenv("MINDIE_SIM_DATA_ROOT", str(capture))
    evidence_roots = _structure_module(monkeypatch, "evidence_roots")
    dsh = _structure_module(monkeypatch, "dsh_generalization_eval")

    cases = evidence_roots.localize_evidence(
        json.loads((STRUCT / "cases.json").read_text()))["cases"]
    reg_by_path = {
        Path(case["source"]["path"]).resolve(): case
        for case in cases
        if case.get("source", {}).get("path")
        and case.get("supported_scopes") != ["engine"]
    }
    for case_id in (
        "decode:a3_glm53flash_heldout_c12_p4k",
        "decode:a5_glm53flash_heldout_c12_p4k",
    ):
        case = next(item for item in cases if item["id"] == case_id)
        source = Path(case["source"]["path"]).resolve()
        assert source.is_relative_to(capture.resolve())
        assert dsh.inventory_capture(source, reg_by_path) == (
            "registered", None)
