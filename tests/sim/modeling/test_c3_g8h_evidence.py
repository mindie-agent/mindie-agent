# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""G8h synthetic white-box counterexamples for scripts/dev/audit_sim_pairs.py."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from scripts.dev import audit_sim_pairs as asp

_TIER = "TIMING_AND_STRUCTURAL_CERTIFIED"
_SHA = "a28bbccfd0000000000000000000000000000001"
_DEL = object()


def _h(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_cap(
    root: Path, eid: str, *, obs_ms: float, sim_ms: float, add_cfg: dict[str, Any],
    options: dict[str, Any], port: str, extra_argv: list[str] | None = None,
    env_ov: dict[str, str] | None = None, meta_ov: dict[str, Any] | None = None,
    row_ov: dict[str, Any] | None = None, idx_ov: dict[str, Any] | None = None,
    timing_ov: dict[str, Any] | None = None, win_ov: dict[str, Any] | None = None,
    cfg_obj: dict[str, Any] | None = None, ranks: int = 2, drop_rank_hash: str | None = None,
    del_file: str | None = None, tamper_file: tuple[str, bytes] | None = None,
    tamper_receipt: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    folder = root / "by_tier" / _TIER / eid
    folder.mkdir(parents=True, exist_ok=True)
    cfg_bytes = json.dumps(cfg_obj or {"model_type": "glm", "hidden_size": 4096}, sort_keys=True).encode()
    (folder / "config.json").write_bytes(cfg_bytes)
    cfg_sha = _h(cfg_bytes)
    csv_text = "Name,Type\nop0,MatMulV2\nop1,RmsNorm\n"
    per_rank: dict[str, Any] = {}
    hashes: dict[str, str] = {"config.json": cfg_sha}
    span_us = obs_ms * 1000.0
    for i in range(ranks):
        rk, fn = f"rank{i}", (f"kernel_details_rank{i}.csv" if i else "kernel_details.csv")
        (folder / fn).write_text(csv_text, encoding="utf-8")
        if drop_rank_hash != rk:
            hashes[fn] = _h(csv_text.encode("utf-8"))
        w1: dict[str, Any] = {"wi": 1, "bb_complete": True, "is_prefill": False, "fwd_span_us": span_us, **(win_ov or {})}
        w2: dict[str, Any] = {"wi": 2, "bb_complete": True, "is_prefill": False, "fwd_span_us": span_us}
        per_rank[rk] = {
            "steady_windows_used": [1, 2], "rank_axis6_pass": True,
            "per_window_compact": [w1, w2], "steady_fwd_span_median_us": span_us, "row_count": 2,
        }
    argv = [
        "vllm", "serve", f"/staged/{eid}", "--port", port,
        "--profiler-config", json.dumps({"torch_profiler_dir": f"/prof/{eid}", "delay": 1}),
        "--additional-config", json.dumps(add_cfg, sort_keys=True), *(extra_argv or []),
    ]
    env = {
        "HCCL_BUFFSIZE": "200", "HCCL_IF_BASE_PORT": "60000" if port == "8000" else "60100",
        "HCCL_NPU_SOCKET_PORT_RANGE": "50000-50099" if port == "8000" else "51000-51099", **(env_ov or {}),
    }
    erc: dict[str, Any] = {
        "serve_argv": list(argv), "parallel": {"tp": 2, "dp": 1, "pp": 1, "ep": 1},
        "workload": {"concurrency": 4, "prompt_tokens": 320, "max_tokens": 32}, "env": env,
    }
    meta: dict[str, Any] = {
        "case_id": f"case_{eid}", "runner_rc": 0, "witness_verified": True, "provenance_verified": True,
        "cann_version": "9.3.0.P253", "vllm_ascend_git_sha": _SHA, "config_sha256": cfg_sha,
        "host_alias": "node-a", "image_digest": "sha256:img0", "devices": [0, 1], "driver_version": "25.0",
        "model": "glm-5.3-flash", "quant": "bf16", "kv_dtype": "bf16", "schema": "v1",
        "scaling": {"scaled_layers": 2}, "weights_mode": "random", "speculative": False,
        "speculative_config": None, "cudagraph_mode": "FULL_DECODE_ONLY", "enable_force_eplb": False,
        "deploy_offload": False, "graph_fusion": False, "serve_argv": argv, "effective_runtime_config": erc,
    }
    for k, v in (meta_ov or {}).items():
        (erc.update(v) if k == "effective_runtime_config" else meta.__setitem__(k, v))
    meta_bytes = json.dumps(meta, sort_keys=True).encode("utf-8")
    (folder / "capture_meta.json").write_bytes(meta_bytes)
    hashes["capture_meta.json"] = _h(meta_bytes)
    receipt: dict[str, Any] = {
        "pool_entry_id": eid, "case_id": meta["case_id"], "admission_tier": _TIER,
        "eligible_for_timing_calibration": True, "verified_layer_count": 2,
        "aclgraph_mode_verified": "FULL_DECODE_ONLY", "source_file_sha256": hashes,
        "timing_stats": {"aggregate": {"all_ranks_pass": True, "rank_count": ranks}, "per_rank": per_rank},
    }
    sig = _h(json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    receipt["signature_sha256"] = sig
    if tamper_receipt:
        receipt["verified_layer_count"] = 3
    (folder / "qa_admission_receipt.json").write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
    if tamper_file:
        (folder / tamper_file[0]).write_bytes(tamper_file[1])
    if del_file:
        (folder / del_file).unlink()
    idx_entry = {
        "pool_entry_id": eid, "admission_tier": _TIER, "eligible_for_timing_calibration": True,
        "receipt_signature_sha256": sig, "model_key": "glm-5.3-flash", "hw_sku": "Ascend910_9362",
        "verified_layer_count": 2, **(idx_ov or {}),
    }
    timing: dict[str, Any] = {
        "quant_group": "BF16", "obs_fwd_ms": obs_ms, "sim_fwd_ms": sim_ms,
        "obs_step_wall_ms": obs_ms + 2.5, "obs_target_span_ms": obs_ms - 1.5, "sim_total_step_ms": sim_ms + 2.0,
    }
    for k, v in (timing_ov or {}).items():
        timing.pop(k, None) if v is _DEL else timing.__setitem__(k, v)
    row = {
        "pool_entry_id": eid, "tier": "TS", "status": "PASS", "model_key": "glm-5.3-flash",
        "hw_sku": "Ascend910_9362", "cann_version": "9.3.0.P253", "stack_pin": "nightly-main@a28bbccfd",
        "release_track": "NIGHTLY", "vllm_ascend_git_sha": _SHA, "effective_bs_per_dp": 4,
        "decode_context": 336, "is_mtp": False, "image_track": "track_b_nightly_main_a3",
        "rank": 0, "rank_source": "rank0", "config_sha256": cfg_sha,
        "options": {"layers": 2, **copy.deepcopy(options)}, "timing": timing,
        "structural_v2": {"observed_launches": 2, "predicted_launches": 2}, **(row_ov or {}),
    }
    return idx_entry, row


def _pair(tmp_path: Path, b_ov: dict[str, Any] | None = None, a_ov: dict[str, Any] | None = None) -> tuple[Path, Path]:
    root = tmp_path / "pool"
    b_kw: dict[str, Any] = {"obs_ms": 10.0, "sim_ms": 10.2, "port": "8000", "add_cfg": {"enable_flashcomm1": False}, "options": {"enable_flashcomm1": False}, **(b_ov or {})}
    a_kw: dict[str, Any] = {"obs_ms": 8.0, "sim_ms": 8.2, "port": "8001", "add_cfg": {"enable_flashcomm1": True}, "options": {"enable_flashcomm1": True}, **(a_ov or {})}
    ib, rb = _make_cap(root, "cap_before", **b_kw)
    ia, ra = _make_cap(root, "cap_after", **a_kw)
    (root / "TRUTH_POOL_INDEX_LOCKED.json").write_text(json.dumps({"timing_and_structural_certified": [ib, ia]}), encoding="utf-8")
    oracle = tmp_path / "oracle.json"
    oracle.write_text(json.dumps({"entries": [rb, ra]}), encoding="utf-8")
    return oracle, root


def _cli(oracle: Path, root: Path, switch: str = "enable_flashcomm1", after: str = "cap_after") -> int:
    return asp.main([str(oracle), str(root), "cap_before", after, "--switch", switch, "--require-single-switch"])


def test_clean_single_switch_pair_passes_and_ignores_rendezvous_ports(tmp_path: Path) -> None:
    oracle, root = _pair(tmp_path)
    res = asp.audit_pair(oracle, root, "cap_before", "cap_after", "enable_flashcomm1")
    assert res["match"] == "single_declared_switch" and res["single_switch_evidence"] is True and res["same_direction"] is True
    assert _cli(oracle, root) == 0


@pytest.mark.parametrize(("extra_argv", "add_cfg", "expected"), [
    (["--compilation-config", '{"cudagraph_capture_sizes":[1,2,4,8]}'], {"enable_flashcomm1": True}, "--compilation-config.cudagraph_capture_sizes"),
    (["--enable-prefix-caching"], {"enable_flashcomm1": True}, "--enable-prefix-caching"),
    ([], {"enable_flashcomm1": True, "enable_shared_expert_dp": True}, "--additional-config.enable_shared_expert_dp"),
])
def test_secondary_cli_knobs_disqualify_single_switch(tmp_path: Path, extra_argv: list[str], add_cfg: dict[str, Any], expected: str) -> None:
    oracle, root = _pair(tmp_path, a_ov={"extra_argv": extra_argv, "add_cfg": add_cfg})
    res = asp.audit_pair(oracle, root, "cap_before", "cap_after", "enable_flashcomm1")
    assert res["match"] == "secondary_changes" and res["single_switch_evidence"] is False
    assert res["additional_differences"] == [expected]
    assert _cli(oracle, root) == 1


@pytest.mark.parametrize("a_ov", [
    {"env_ov": {"HCCL_BUFFSIZE": "400"}},
    {"env_ov": {"ASCEND_LAUNCH_BLOCKING": "1"}},
    {"env_ov": {"HCCL_NPU_SOCKET_PORT_RANGE": "50000-50199"}},
    {"meta_ov": {"devices": [2, 3]}},
    {"row_ov": {"is_mtp": True}},
    {"meta_ov": {"speculative": True, "speculative_config": {"num_speculative_tokens": 1}}},
])
def test_env_device_and_mtp_confounding_rejected(tmp_path: Path, a_ov: dict[str, Any]) -> None:
    oracle, root = _pair(tmp_path, a_ov=a_ov)
    with pytest.raises(ValueError):
        asp.audit_pair(oracle, root, "cap_before", "cap_after", "enable_flashcomm1")
    assert _cli(oracle, root) == 2


def test_ascend_compilation_config_bundled_subswitches_disqualified(tmp_path: Path) -> None:
    b_cfg = {"enable_npugraph_ex": False, "enable_static_kernel": False}
    a_cfg = {"enable_npugraph_ex": True, "enable_static_kernel": True}
    oracle, root = _pair(tmp_path, b_ov={"add_cfg": {"ascend_compilation_config": b_cfg}, "options": {"ascend_compilation_config": b_cfg}}, a_ov={"add_cfg": {"ascend_compilation_config": a_cfg}, "options": {"ascend_compilation_config": a_cfg}})
    res = asp.audit_pair(oracle, root, "cap_before", "cap_after", "ascend_compilation_config")
    assert res["match"] == "joint_change" and res["single_switch_evidence"] is False
    assert _cli(oracle, root, switch="ascend_compilation_config") == 1


def test_metadata_cudagraph_capture_sizes_drift_rejected(tmp_path: Path) -> None:
    oracle, root = _pair(tmp_path, b_ov={"meta_ov": {"cudagraph_capture_sizes": [1, 2, 4], "effective_runtime_config": {"cudagraph_capture_sizes": [1, 2, 4]}}}, a_ov={"meta_ov": {"cudagraph_capture_sizes": [1, 2, 4, 8], "effective_runtime_config": {"cudagraph_capture_sizes": [1, 2, 4, 8]}}})
    with pytest.raises(ValueError):
        asp.audit_pair(oracle, root, "cap_before", "cap_after", "enable_flashcomm1")


@pytest.mark.parametrize(("b_ov", "a_ov", "exc"), [
    ({}, {"tamper_receipt": True}, ValueError),
    ({}, {"idx_ov": {"receipt_signature_sha256": "0" * 64}}, ValueError),
    ({}, {"tamper_file": ("kernel_details.csv", b"Name,Type\nop0,FakeOp\n")}, ValueError),
    ({}, {"tamper_file": ("config.json", b'{"hidden_size":8192}')}, ValueError),
    ({}, {"drop_rank_hash": "rank1"}, ValueError),
    ({}, {"del_file": "kernel_details_rank1.csv"}, FileNotFoundError),
    ({}, {"ranks": 1}, ValueError),
    ({}, {"row_ov": {"hw_sku": "Ascend950DT_9582"}, "idx_ov": {"hw_sku": "Ascend950DT_9582"}}, ValueError),
    ({"row_ov": {"hw_sku": "Ascend910B4"}, "idx_ov": {"hw_sku": "Ascend910B4"}}, {"row_ov": {"hw_sku": "Ascend910B4"}, "idx_ov": {"hw_sku": "Ascend910B4"}}, ValueError),
    ({}, {"row_ov": {"cann_version": "9.3.0.P257"}, "meta_ov": {"cann_version": "9.3.0.P257"}}, ValueError),
    ({}, {"meta_ov": {"cann_version": "9.3.0.P257"}}, ValueError),
    ({}, {"row_ov": {"stack_pin": "v0.34.0rc1@f76408ca"}}, ValueError),
    ({}, {"meta_ov": {"vllm_ascend_git_sha": "f76408ca" + "9" * 32}}, ValueError),
    ({}, {"meta_ov": {"image_digest": "sha256:img1"}}, ValueError),
])
def test_provenance_hash_rank_and_version_drift_rejected(tmp_path: Path, b_ov: dict[str, Any], a_ov: dict[str, Any], exc: type[Exception]) -> None:
    oracle, root = _pair(tmp_path, b_ov=b_ov, a_ov=a_ov)
    with pytest.raises(exc):
        asp.audit_pair(oracle, root, "cap_before", "cap_after", "enable_flashcomm1")
    assert _cli(oracle, root) == 2


@pytest.mark.parametrize("a_ov", [{"cfg_obj": {"model_type": "glm", "hidden_size": 8192}}, {"row_ov": {"config_sha256": "f" * 64}}])
def test_config_sha256_drift_and_tampering_rejected(tmp_path: Path, a_ov: dict[str, Any]) -> None:
    oracle, root = _pair(tmp_path, a_ov=a_ov)
    with pytest.raises(ValueError):
        asp.audit_pair(oracle, root, "cap_before", "cap_after", "enable_flashcomm1")


@pytest.mark.parametrize("row_sha", ["a28bbccf", ""])
def test_vllm_ascend_git_sha_prefix_bypass_rejected(tmp_path: Path, row_sha: str) -> None:
    oracle, root = _pair(tmp_path, b_ov={"row_ov": {"vllm_ascend_git_sha": row_sha}, "meta_ov": {"vllm_ascend_git_sha": "a28bbccf" + "1" * 32}}, a_ov={"row_ov": {"vllm_ascend_git_sha": row_sha}, "meta_ov": {"vllm_ascend_git_sha": "a28bbccf" + "2" * 32}})
    with pytest.raises(ValueError):
        asp.audit_pair(oracle, root, "cap_before", "cap_after", "enable_flashcomm1")


@pytest.mark.parametrize(("a_ov", "exc"), [
    ({"timing_ov": {"obs_fwd_ms": 10.5}}, ValueError),  # step wall clock substituted
    ({"timing_ov": {"obs_fwd_ms": 6.5}}, ValueError),   # target clock substituted
    ({"timing_ov": {"obs_fwd_ms": _DEL}}, KeyError),
    ({"timing_ov": {"obs_fwd_ms": None}}, ValueError),
    ({"timing_ov": {"obs_fwd_ms": 0.0}}, ValueError),
    ({"timing_ov": {"sim_fwd_ms": _DEL}}, KeyError),
    ({"timing_ov": {"sim_fwd_ms": None}}, ValueError),
    ({"timing_ov": {"sim_fwd_ms": 0}}, ValueError),
    ({"timing_ov": {"sim_fwd_ms": float("nan")}}, ValueError),
    ({"win_ov": {"fwd_span_us": None}}, ValueError),
    ({"win_ov": {"is_prefill": True}}, ValueError),
])
def test_clock_mixing_and_missing_durations_rejected(tmp_path: Path, a_ov: dict[str, Any], exc: type[Exception]) -> None:
    oracle, root = _pair(tmp_path, a_ov=a_ov)
    with pytest.raises(exc):
        asp.audit_pair(oracle, root, "cap_before", "cap_after", "enable_flashcomm1")
    assert _cli(oracle, root) == 2


@pytest.mark.parametrize(("a_ov", "after_id"), [
    ({"row_ov": {"model_key": "kimi-k3"}, "idx_ov": {"model_key": "kimi-k3"}}, "cap_after"),
    ({"meta_ov": {"model": "kimi-k3"}}, "cap_after"),
    ({"options": {"enable_flashcomm1": True, "enable_shared_expert_dp": True}, "add_cfg": {"enable_flashcomm1": True, "enable_shared_expert_dp": True}}, "cap_after"),
    ({}, "cap_before"),
    ({"options": {"enable_flashcomm1": False}, "add_cfg": {"enable_flashcomm1": False}}, "cap_after"),
    ({"add_cfg": {"enable_flashcomm1": False}}, "cap_after"),
])
def test_cross_model_multiswitch_and_noop_switches_rejected(tmp_path: Path, a_ov: dict[str, Any], after_id: str) -> None:
    oracle, root = _pair(tmp_path, a_ov=a_ov)
    with pytest.raises(ValueError):
        asp.audit_pair(oracle, root, "cap_before", after_id, "enable_flashcomm1")
    assert _cli(oracle, root, after=after_id) == 2


def test_scoped_tp_joint_change_and_zero_gain_noop_rejected(tmp_path: Path) -> None:
    b_tp = {"qkv_iproj_tensor_parallel_size": 1, "lmhead_tensor_parallel_size": 1}
    a_tp = {"qkv_iproj_tensor_parallel_size": 2, "lmhead_tensor_parallel_size": 2}
    oracle, root = _pair(tmp_path / "joint", b_ov={"add_cfg": {"finegrained_tp_config": b_tp}, "options": {"scoped_tp_config": b_tp}}, a_ov={"add_cfg": {"finegrained_tp_config": a_tp}, "options": {"scoped_tp_config": a_tp}})
    res = asp.audit_pair(oracle, root, "cap_before", "cap_after", "scoped_tp_config")
    assert res["match"] == "joint_change" and res["single_switch_evidence"] is False
    assert _cli(oracle, root, switch="scoped_tp_config") == 1
    oracle2, root2 = _pair(tmp_path / "noop", a_ov={"obs_ms": 10.0, "sim_ms": 10.2})
    assert asp.audit_pair(oracle2, root2, "cap_before", "cap_after", "enable_flashcomm1")["same_direction"] is False
    assert _cli(oracle2, root2) == 1
