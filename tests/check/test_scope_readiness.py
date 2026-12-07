# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Public regressions for canonical sharing scope and read-only readiness."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.check.checkpoint import check_checkpoint
from mindie_agent.check.env_check import check_comm, check_env
from mindie_agent.cli.main import main
from mindie_agent.core import consent
from mindie_agent.core.outcome import Deadline, PreconditionError
from mindie_agent.core.process import ProcessSpec, run_owned

pytestmark = pytest.mark.tier0


def _write_consent(config: Path, **scope) -> consent.ConsentRecord:
    return consent.write_consent(
        tier=consent.ConsentTier.CONTRIBUTE_ALL, config_home=config, updated_by="test", **scope,
    )


def _allows(config: Path, path: Path) -> bool:
    return all(
        consent.evaluate_consent(action, config_home=config, project_path=path).state is consent.ConsentState.ALLOWED
        for action in ("kb_publish_public", "diag_report_public")
    )


def _symlink_directory(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except TimeoutError:
        raise
    except OSError as exc:
        if sys.platform == "win32" and getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows account lacks filesystem symlink privileges")
        raise


@pytest.mark.parametrize("raw", ("", "   ", ".", "project", "file", "missing", "broken"))
def test_sharing_root_must_resolve_to_existing_absolute_directory(tmp_path, monkeypatch, capsys, raw):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "project").mkdir()
    (tmp_path / "file").touch()
    if raw == "broken":
        _symlink_directory(tmp_path / "broken", tmp_path / "missing")
    root = str(tmp_path / raw) if raw in ("file", "missing", "broken") else raw
    assert main([
        "sharing", "set", "contribute-all", "--project-root", root,
        "--config-home", str(tmp_path / "config"), "--json",
    ]) == 10
    assert json.loads(capsys.readouterr().out)["error_code"] == "INVALID_PROJECT_ROOT"
    assert not (tmp_path / "config" / "privacy.json").exists()


def test_sharing_pins_granted_target_and_checks_path_components(tmp_path, capsys):
    cfg = tmp_path / "config"
    first, second, sibling, added = (tmp_path / name for name in ("project", "other", "project-private", "added"))
    for directory in (first, second, sibling, added):
        (directory / "child").mkdir(parents=True)
    link = tmp_path / "selected"
    _symlink_directory(link, first)

    assert main(["sharing", "set", "contribute-all", "--project-root", str(link), "--config-home", str(cfg)]) == 0
    assert consent.read_consent(config_home=cfg).record.project_roots == (os.path.normcase(str(first.resolve())),)
    assert _allows(cfg, first / "child")
    source = first / "child" / "main.py"
    source.touch()
    assert _allows(cfg, source)
    assert _allows(cfg, link / "child" / "pending" / "main.py")
    (first / "escape").symlink_to(second, target_is_directory=True)
    assert not _allows(cfg, first / "escape" / "pending.py")
    assert _allows(cfg, link)
    assert not _allows(cfg, sibling)
    link.unlink()
    link.symlink_to(second, target_is_directory=True)
    assert not _allows(cfg, link)
    assert _allows(cfg, first)
    first.rename(tmp_path / "original")
    first.symlink_to(second, target_is_directory=True)
    assert not _allows(cfg, first)
    assert not _allows(cfg, first / "pending.py")
    assert not _allows(cfg, second)

    _write_consent(cfg, grant_project_roots=[str(added)])
    assert _allows(cfg, added)
    assert not _allows(cfg, second)
    capsys.readouterr()
    assert main(["sharing", "status", "--project", str(second), "--config-home", str(cfg), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["tier"] == "contribute-all"
    assert status["actions"]["kb_publish_public"] == "withdrawn"


@pytest.mark.parametrize("corruption", ("implicit", "blank", "relative", "digest", "duplicated", "duplicate_json_field"))
def test_persisted_ambiguous_scope_cannot_authorize_outbound(tmp_path, capsys, corruption):
    root = tmp_path / "project"
    root.mkdir()
    _write_consent(tmp_path, project_roots=[str(root)])
    path = tmp_path / "privacy.json"
    data = json.loads(path.read_text())
    if corruption == "implicit":
        data.update(project_roots=[], scope_key="global")
    elif corruption == "blank":
        data["project_roots"] = [""]
    elif corruption == "relative":
        data["project_roots"] = ["project"]
    elif corruption == "digest":
        data["scope_key"] = "0" * 64
    elif corruption == "duplicated":
        data["project_roots"] *= 2
    raw = json.dumps(data)
    if corruption == "duplicate_json_field":
        raw = raw[:-1] + ', "scope_key": "explicit_global"}'
    path.write_text(raw)
    assert consent.read_consent(config_home=tmp_path).state is consent.ConsentState.UNAVAILABLE
    assert not _allows(tmp_path, root)
    assert main(["sharing", "set", "contribute-all", "--config-home", str(tmp_path), "--json"]) == 10
    assert json.loads(capsys.readouterr().out)["error_code"] == "SHARING_SCOPE_REQUIRED"
    assert path.read_text() == raw


@pytest.mark.parametrize("project_path", ("", "  ", "relative.py", "bad\x00path"))
def test_scoped_consent_rejects_malformed_project_paths(tmp_path, project_path):
    _write_consent(tmp_path, project_roots=[str(tmp_path)])
    decision = consent.evaluate_consent("kb_distill_local", project_path=project_path, config_home=tmp_path)
    assert decision.state is consent.ConsentState.WITHDRAWN
    assert decision.reason == "kb_distill_local_denied:project_path_unavailable"


@pytest.mark.parametrize("tier", (consent.ConsentTier.DIAG_ONLY, consent.ConsentTier.CONTRIBUTE_ALL))
@pytest.mark.parametrize("prior_local", (False, True))
def test_outbound_scope_requirement_is_opt_in(tmp_path, tier, prior_local):
    if prior_local:
        consent.write_consent(tier=consent.ConsentTier.LOCAL_ASSIST, config_home=tmp_path, updated_by="test")
        assert consent.evaluate_consent("kb_distill_local", config_home=tmp_path).state is consent.ConsentState.ALLOWED
    prior = consent.read_consent(config_home=tmp_path)

    with pytest.raises(PreconditionError) as caught:
        consent.write_consent(tier=tier, require_explicit_scope=True, config_home=tmp_path, updated_by="test")
    assert caught.value.error_code == "SHARING_SCOPE_REQUIRED"
    assert consent.read_consent(config_home=tmp_path) == prior

    record = consent.write_consent(tier=tier, config_home=tmp_path, updated_by="test")
    assert record.project_roots == ()
    assert consent.evaluate_consent("diag_report_public", config_home=tmp_path).state is consent.ConsentState.ALLOWED
    with pytest.raises(PreconditionError, match="explicit sharing scope"):
        consent.write_consent(tier=tier, require_explicit_scope=True, config_home=tmp_path, updated_by="test")
    assert consent.read_consent(config_home=tmp_path).record == record


@pytest.mark.parametrize("scope_arg", ("project_roots", "grant_project_roots"))
def test_outbound_consent_rejects_empty_scope_selection(tmp_path, scope_arg):
    with pytest.raises(PreconditionError) as caught:
        _write_consent(tmp_path, **{scope_arg: []})
    assert caught.value.error_code == "SHARING_SCOPE_REQUIRED"
    assert not (tmp_path / "privacy.json").exists()
    _write_consent(tmp_path, project_roots=[], clear_project_roots=True, require_explicit_scope=True)
    assert _allows(tmp_path, tmp_path)


def test_sharing_allow_root_rejects_relative_alias_of_pinned_directory(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "config"
    root = tmp_path / "project"
    root.mkdir()
    prior = _write_consent(cfg, project_roots=[str(root)])
    monkeypatch.chdir(tmp_path)
    assert main(["sharing", "allow-root", "project", "--config-home", str(cfg), "--json"]) == 10
    assert json.loads(capsys.readouterr().out)["error_code"] == "INVALID_PROJECT_ROOT"
    assert consent.read_consent(config_home=cfg).record == prior


def _shard(path: Path, tensors, *, truncate_by=0):
    header = {}
    cursor = 0
    for name, dtype, shape, size in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + size]}
        cursor += size
    raw = json.dumps(header).encode()
    with path.open("wb") as handle:
        handle.write(len(raw).to_bytes(8, "little") + raw)
        handle.truncate(8 + len(raw) + cursor - truncate_by)
    return header


def _run_worker(_target, script, payload):
    result = run_owned(ProcessSpec(
        (sys.executable, "-I", "-S", "-c", script),
        Deadline.from_timeout(10),
        stdin_bytes=json.dumps(payload).encode(),
    ))
    assert result.exit_code == 0, result.stderr.decode()
    return json.loads(result.stdout)


@pytest.mark.skipif(sys.platform != "linux", reason="The checkpoint fixture uses sparse Linux files.")
def test_decoder_gqa_exact_capacity_and_partial_totals(tmp_path, capsys):
    expected = 17_347_848_354
    config = {
        "torch_dtype": "float32",
        "decoder_config": {
            "hidden_size": 3584, "num_attention_heads": 28,
            "num_key_value_heads": 4, "dtype": "bfloat16",
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    count = 0
    projections = []
    for projection, width in (("q", 3584), ("k", 512), ("v", 512)):
        size = width * 3584 * 2
        projections.append((f"language_model.layers.0.self_attn.{projection}_proj.weight", "BF16", [width, 3584], size))
        count += size
    weights = ("model.weight", "U8", [expected - count], expected - count)
    primary = "model-00001-of-00002.safetensors"
    second = "model-00002-of-00002.safetensors"
    _shard(tmp_path / primary, (*projections,))
    _shard(tmp_path / second, (weights,))
    index = {name: primary for name, *_ in projections} | {weights[0]: second}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

    model = str(tmp_path)
    assert main(["check", "checkpoint", model, "--per-die-hbm-gb", "17.5", "--json"]) == 3
    payload = json.loads(capsys.readouterr().out)["payload"]
    assert payload["head_dim"] == 128 and payload["head_dim_elem_bytes"] == 2
    assert payload["ub_32b_aligned"] is True
    assert payload["total_weight_bytes"] == payload["estimated_per_die_weight_bytes"] == expected
    assert payload["hbm_weight_limit_bytes"] == 16_625_000_000
    assert payload["structurally_valid"] and payload["weight_totals_complete"]
    assert payload["fits_hbm"] is False
    remote = check_checkpoint(f"worker:{tmp_path}", per_die_hbm_gb=17.5, remote_runner=_run_worker)
    assert remote.total_weight_bytes == expected
    assert remote.fits_hbm is False and remote.executed_remotely

    config_path.write_text(json.dumps({**config, "head_dim": 136}))
    wrong = check_checkpoint(tmp_path, dtype="float32")
    assert wrong.head_dim == 136 and wrong.ub_32b_aligned is None
    assert not wrong.structurally_valid
    assert {issue.code for issue in wrong.issues} == {"attention_projection_shape_mismatch"}

    config_path.write_text(json.dumps(config))
    _shard(tmp_path / second, (weights,), truncate_by=1)
    truncated = check_checkpoint(tmp_path, per_die_hbm_gb=17.5)
    assert truncated.truncated_shards == (second,)
    assert truncated.total_weight_bytes == count and not truncated.weight_totals_complete
    assert truncated.fits_hbm is None
    (tmp_path / second).unlink()
    missing = check_checkpoint(tmp_path)
    assert missing.missing_shards == (second,)
    assert missing.total_weight_bytes == count and not missing.weight_totals_complete


@pytest.mark.parametrize("capacity", (float("nan"), float("inf"), float("-inf"), 0))
def test_checkpoint_rejects_nonfinite_or_nonpositive_capacity(tmp_path, capacity):
    with pytest.raises(ValueError, match="finite and > 0"):
        check_checkpoint(tmp_path, per_die_hbm_gb=capacity)


def test_mla_projection_geometry(tmp_path):
    config = {
        "hidden_size": 32, "num_attention_heads": 2, "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16, "v_head_dim": 16, "kv_lora_rank": 16,
        "q_lora_rank": 16, "dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    shapes = {"q_b_proj": (64, 16), "kv_a_proj_with_mqa": (32, 32), "kv_b_proj": (64, 16)}
    _shard(tmp_path / "model.safetensors", (
        (f"model.layers.0.self_attn.{name}.weight", "BF16", [out, inp], out * inp * 2)
        for name, (out, inp) in shapes.items()
    ))
    report = check_checkpoint(tmp_path)
    assert report.valid and report.head_dim == 32


@pytest.mark.parametrize(("dtype", "elem_bytes", "output", "stored_input", "valid"), (
    ("I32", 4, 3584, 448, True),   # INT4 in 32-bit storage
    ("I32", 4, 3584, 896, True),   # INT8 in 32-bit storage
    ("I8", 1, 3584, 1792, True),   # INT4 in byte storage
    ("U8", 1, 3584, 1792, True),
    ("I32", 4, 448, 3584, True),   # INT4 packed on the output axis
    ("U8", 1, 1792, 3584, True),
    ("I32", 4, 3584, 449, False),
    ("I32", 4, 3583, 448, False),
    ("I8", 1, 3584, 448, False),
    ("BF16", 2, 3584, 448, False),
))
def test_attention_geometry_validates_packed_projection_width(tmp_path, dtype, elem_bytes, output, stored_input, valid):
    (tmp_path / "config.json").write_text(json.dumps({
        "hidden_size": 3584, "num_attention_heads": 28, "dtype": "bfloat16",
    }))
    _shard(tmp_path / "model.safetensors", ((
        "model.layers.0.self_attn.q_proj.weight", dtype, [output, stored_input], output * stored_input * elem_bytes,
    ),))
    report = check_checkpoint(tmp_path)
    assert report.head_dim == 128
    assert report.valid is valid
    assert {issue.code for issue in report.issues} == (set() if valid else {"attention_projection_shape_mismatch"})


@pytest.mark.parametrize("visible_devices", (None, "", "  "))
def test_comm_public_route_keeps_cpu_evidence_and_never_spills(tmp_path, capsys, visible_devices, ssh_probe):
    env = {} if visible_devices is None else {"ASCEND_RT_VISIBLE_DEVICES": visible_devices}
    ssh_probe.write_text(json.dumps({
        "env": env,
        "davinci_devices": [],
        "network_inventory": {"interfaces": ["lo", "eth0"], "rdma": [], "error": None},
    }), encoding="utf-8")
    files_before = set(tmp_path.rglob("*"))
    assert main([
        "check", "comm", "--target", "worker", "--world-size", "2", "--rank", "1", "--multi-node",
        "--master-addr", "node.example", "--master-port", "29500",
        "--interface", "=eth0", "--no-shm", "--shm-dir", str(tmp_path / "absent"), "--json",
    ]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["spill"] is None
    payload = doc["payload"]
    assert payload["status"] == "incomplete" and payload["executed_remotely"]
    checks = {item["item"]: item["status"] for item in payload["observations"]}
    assert checks == {
        "rank": "checked", "rendezvous": "checked", "nic": "checked", "hccl_env": "checked",
        "shm": "skipped", "devices": "unavailable", "topology": "unavailable", "connectivity": "skipped",
    }
    assert set(tmp_path.rglob("*")) == files_before


def test_comm_reports_local_rank_out_of_range_when_all_devices_hidden(ssh_probe):
    ssh_probe.write_text(json.dumps({
        "env": {"ASCEND_RT_VISIBLE_DEVICES": ""},
        "davinci_devices": ["/dev/davinci0"],
        "network_inventory": {"interfaces": ["lo"], "rdma": [], "error": None},
    }), encoding="utf-8")
    report = check_comm(
        target="worker", check_shm=False, env_overrides={"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0"},
    )
    devices = next(item for item in report.observations if item.item == "devices")
    assert devices.issue is not None
    assert devices.issue.code == "invalid_device_mapping"
    assert devices.evidence == ("LOCAL_RANK exceeds the visible device count.",)


def test_comm_conflicts_keep_item_evidence(tmp_path, capsys):
    assert main([
        "check", "comm", "--world-size", "2", "--rank", "2", "--multi-node",
        "--master-addr", "localhost", "--master-port", "0", "--no-shm",
        "--shm-dir", str(tmp_path), "--json",
    ]) == 3
    doc = json.loads(capsys.readouterr().out)
    assert doc["error_code"] == "COMM_PREFLIGHT_FAILED"
    assert {item["issue"]["code"] for item in doc["payload"]["observations"] if item["issue"]} >= {
        "invalid_rank_config", "invalid_rendezvous",
    }


def test_remote_comm_uses_one_read_only_probe(tmp_path):
    marker = tmp_path / "hccl-marker"
    marker.write_text("unchanged")
    calls = []

    def run(target, script, payload):
        calls.append(target)
        return _run_worker(target, script, payload)

    report = check_comm(
        target="worker", shm_dir=tmp_path, remote_runner=run,
        env_overrides={"WORLD_SIZE": "1", "RANK": "0", "HCCL_EXEC_TIMEOUT": "0"},
    )
    assert calls == ["worker"] and report.executed_remotely
    checks = {item.item: item for item in report.observations}
    assert checks["hccl_env"].issue is None
    assert checks["shm"].status == "checked"
    assert "HCCL entries observed: 1." in checks["shm"].evidence
    assert marker.read_text() == "unchanged"


def test_vanished_pid_is_actionable_in_local_cli_and_remote_probe(tmp_path, capsys):
    pid = 2_147_483_647
    assert main(["check", "env", "--pid", str(pid), "--json"]) == 10
    result = json.loads(capsys.readouterr().out)
    assert result["error_code"] == "PROCESS_ENV_UNAVAILABLE"
    assert "live process" in result["remediation"]
    with pytest.raises(PreconditionError) as captured:
        check_env(target="worker", pid=pid, shm_dir=tmp_path, remote_runner=_run_worker)
    assert captured.value.error_code == result["error_code"]
