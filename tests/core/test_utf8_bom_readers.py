# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify UTF-8 BOM tolerance across loaders used with Windows PowerShell 5.1."""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import pytest

_BOM = b"\xef\xbb\xbf"


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {}
    offset = 0
    blobs: list[bytes] = []
    for name, (dtype, shape, payload) in tensors.items():
        end = offset + len(payload)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        blobs.append(payload)
        offset = end
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(blobs))


@pytest.mark.tier0
def test_bug57_consent_and_read_text_utf8_sig(tmp_path: Path) -> None:
    from mindie_agent.core.consent import ConsentState, ConsentTier, read_consent, write_consent
    from mindie_agent.core.io import read_text_utf8, read_text_utf8_sig

    bom_file = tmp_path / "bom.txt"
    bom_file.write_bytes(_BOM + b"hello")
    assert read_text_utf8_sig(bom_file) == "hello"
    # Existing read_text_utf8 remains exact-byte preserving.
    assert read_text_utf8(bom_file) == "\ufeffhello"

    write_consent(tier=ConsentTier.CONTRIBUTE_ALL, updated_by="tester", config_home=tmp_path)
    privacy_path = tmp_path / "privacy.json"
    privacy_path.write_bytes(_BOM + privacy_path.read_bytes())
    decision = read_consent(config_home=tmp_path)
    assert decision.state is ConsentState.ALLOWED
    assert decision.record is not None and decision.record.choice_revision == 1


@pytest.mark.tier0
def test_bug57_debugger_trace_compare_and_slim_moe_utf8_bom(tmp_path: Path) -> None:
    from mindie_agent.debugger.slim_moe import slim_moe_checkpoint
    from mindie_agent.debugger.trace_compare import compare_traces_json

    ref_p = tmp_path / "ref.json"
    tgt_p = tmp_path / "tgt.json"
    ref_p.write_bytes(_BOM + b'[{"name": "l0", "values": [1.0, 2.0, 3.0]}]\r\n')
    tgt_p.write_bytes(_BOM + b'[{"name": "l0", "values": [1.0, 2.0, 3.0]}]\r\n')
    report = compare_traces_json(ref_p, tgt_p)
    assert report.status == "ok" and report.first_divergent_name is None

    in_dir = tmp_path / "moe_in"
    out_dir = tmp_path / "moe_out"
    in_dir.mkdir()
    shard_name = "model-00001-of-00001.safetensors"
    _write_minimal_safetensors(
        in_dir / shard_name,
        {
            "model.layers.0.mlp.gate.weight": ("BF16", [4, 4], b"\x00\x3f" * 16),
            "model.layers.0.mlp.experts.0.w1.weight": ("BF16", [4, 4], b"\x00\x3f" * 16),
            "model.layers.0.mlp.experts.1.w1.weight": ("BF16", [4, 4], b"\x00\x3f" * 16),
            "model.layers.0.mlp.experts.2.w1.weight": ("BF16", [4, 4], b"\x00\x3f" * 16),
            "model.layers.0.mlp.experts.3.w1.weight": ("BF16", [4, 4], b"\x00\x3f" * 16),
        },
    )
    cfg = {"model_type": "qwen3_moe", "num_experts": 4, "num_experts_per_tok": 2}
    idx = {
        "metadata": {},
        "weight_map": {
            "model.layers.0.mlp.gate.weight": shard_name,
            "model.layers.0.mlp.experts.0.w1.weight": shard_name,
            "model.layers.0.mlp.experts.1.w1.weight": shard_name,
            "model.layers.0.mlp.experts.2.w1.weight": shard_name,
            "model.layers.0.mlp.experts.3.w1.weight": shard_name,
        },
    }
    (in_dir / "config.json").write_bytes(_BOM + json.dumps(cfg).encode("utf-8"))
    (in_dir / "model.safetensors.index.json").write_bytes(_BOM + json.dumps(idx).encode("utf-8"))
    summary = slim_moe_checkpoint(in_dir, out_dir, target_routed_experts=2)
    assert summary.target_routed_experts == 2
    assert json.loads((out_dir / "config.json").read_text(encoding="utf-8"))["num_experts"] == 2


@pytest.mark.tier0
def test_bug57_checkpoint_doctor_lease_and_workflow_specs_utf8_bom(tmp_path: Path) -> None:
    from mindie_agent.check.checkpoint import check_checkpoint
    from mindie_agent.diagnostics.bundle_doctor import _read_machines_sanitized
    from mindie_agent.offload.router import _load_lease_json_file
    from mindie_agent.profiler.capture.lease_receipt import load_lease_file, load_lease_json
    from mindie_agent.workflows.calibrate_stack import read_calibration_manifest

    # 1. check/checkpoint: BOM config.json + quant_model_description.json + model.safetensors.index.json
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _write_minimal_safetensors(
        ckpt / "model.safetensors",
        {"model.embed_tokens.weight": ("BF16", [4, 4], b"\x00\x3f" * 16)},
    )
    (ckpt / "config.json").write_bytes(_BOM + b'{"model_type": "qwen2", "hidden_size": 4, "num_attention_heads": 1}')
    (ckpt / "quant_model_description.json").write_bytes(_BOM + b'{"model_quant_type": "BF16"}')
    (ckpt / "model.safetensors.index.json").write_bytes(
        _BOM + b'{"weight_map": {"model.embed_tokens.weight": "model.safetensors"}}'
    )
    ckpt_report = check_checkpoint(ckpt)
    error_codes = [i.code for i in ckpt_report.issues if i.severity == "error"]
    assert "invalid_checkpoint_metadata" not in error_codes
    assert "invalid_checkpoint_index" not in error_codes

    # 2. diagnostics/bundle_doctor: BOM machines.json
    cfg_home = tmp_path / "cfg_home"
    cfg_home.mkdir()
    (cfg_home / "machines.json").write_bytes(
        _BOM + b'{"schema_version": "mindie-machines/2", "machines": {"a5": {"ssh_host": "192.0.2.57"}}}'
    )
    entries, err = _read_machines_sanitized(cfg_home)
    assert err is None and entries["a5"]["ssh_host"] == "192.0.2.57"

    # 3. offload/router + profiler/capture/lease_receipt: BOM lease receipt JSON
    lease_p = tmp_path / "lease.json"
    lease_doc = {
        "schema_version": "mindie-lease-receipt/1",
        "lease_id": "lease-bom-1",
        "host": "a5",
        "coordination_epoch": 1,
        "fence_token": 7,
        "allowed_phy_ids": [0],
        "ascend_rt_visible_devices": "0",
    }
    lease_p.write_bytes(_BOM + json.dumps(lease_doc).encode("utf-8"))
    assert _load_lease_json_file(lease_p)["lease_id"] == "lease-bom-1"
    assert load_lease_file(lease_p)["lease_id"] == "lease-bom-1"
    assert load_lease_json("\ufeff" + json.dumps(lease_doc))["lease_id"] == "lease-bom-1"

    # 4. workflows/calibrate_stack: BOM JSON calibration manifest files
    spec_json = tmp_path / "spec.json"
    spec_json.write_bytes(_BOM + b'{"schema_version": "mindie-calibration-bundle/1", "phase": "phase_a_empirical"}')
    bundle_doc, bundle_manifest = read_calibration_manifest(spec_json, failure=ValueError)
    assert bundle_doc["schema_version"] == "mindie-calibration-bundle/1" and bundle_manifest == spec_json


@pytest.mark.tier0
def test_bug62_profiler_utf8_bom_cli_trace_values_and_structure_mapping(tmp_path: Path) -> None:
    """Profiler query, trace, CLI JSON, and structure mapping readers tolerate UTF-8 BOM."""
    import io
    import sqlite3

    from mindie_agent.profiler.analyze.structure_mapping import _read_raw_mapping
    from mindie_agent.profiler.cli.main import main as profiler_main
    from mindie_agent.profiler.sources.sources_trace_stream import iter_trace_events
    from mindie_agent.profiler.sources.values import load_cli_json

    # 1. profiler sql --query-file with UTF-8 BOM + CRLF
    db_path = tmp_path / "sample.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.execute("INSERT INTO t VALUES (42)")
        conn.commit()
    finally:
        conn.close()
    qfile = tmp_path / "query.sql"
    qfile.write_bytes(_BOM + b"SELECT x FROM t\r\n")
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = profiler_main(
        ["sql", "--db", str(db_path), "--query-file", str(qfile)],
        stdout=out_buf,
        stderr=err_buf,
    )
    assert rc == 0, err_buf.getvalue()
    assert "42" in out_buf.getvalue()

    # 2. sources_trace_stream.iter_trace_events with UTF-8 BOM trace JSON
    trace_path = tmp_path / "trace_view.json"
    trace_path.write_bytes(_BOM + b'{"traceEvents": [{"name": "MatMul", "ph": "X", "ts": 1, "dur": 2}]}\r\n')
    events = list(iter_trace_events(trace_path))
    assert len(events) == 1 and events[0]["name"] == "MatMul"

    # 3. profiler/sources/values.load_cli_json with UTF-8 BOM
    cli_json = tmp_path / "input.json"
    cli_json.write_bytes(_BOM + b'{"k": 123}\r\n')
    assert load_cli_json(cli_json) == {"k": 123}

    # 4. profiler/analyze/structure_mapping._read_raw_mapping with UTF-8 BOM
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_bytes(_BOM + b'{"schema_version": "mindie-profile-structure-mapping/1", "layers": []}\r\n')
    loaded_map = _read_raw_mapping(mapping_path, "mindie-profile-structure-mapping/1")
    assert loaded_map["schema_version"] == "mindie-profile-structure-mapping/1"


@pytest.mark.tier0
def test_bug62_remote_auth_and_askpass_read_utf8_bom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.core.outcome import Deadline, OutcomeState
    from mindie_agent.core.process import ProcessSpec, run_owned
    from mindie_agent.remote import auth as remote_auth

    monkeypatch.setenv("REMOTE_DEV_AUTH_DIR", str(tmp_path / "auth"))
    auth_dir = tmp_path / "auth"
    profiles_dir = auth_dir / "profiles"
    profiles_dir.mkdir(parents=True)
    prof_doc = {
        "auth_id": "bom-prof",
        "host": "192.0.2.62",
        "user": "ops",
        "port": 22,
        "identity_file": str(tmp_path / "id_ed25519"),
        "identity_sha256": "a" * 64,
        "fallback_mode": "none",
        "has_stored_secret": False,
        "known_hosts_policy": "accept-new",
    }
    (profiles_dir / "bom-prof.json").write_bytes(_BOM + json.dumps(prof_doc).encode("utf-8"))
    loaded_prof = remote_auth.load_auth_profile("bom-prof")
    assert loaded_prof is not None and loaded_prof.host == "192.0.2.62"

    (auth_dir / "credentials.json").write_bytes(
        _BOM + b'{"entries": {"ops@192.0.2.62:22": "secret-val"}}'
    )
    assert remote_auth._read_credentials_table() == {"ops@192.0.2.62:22": "secret-val"}

    sec_file = tmp_path / "askpass_secret.txt"
    sec_file.write_bytes(_BOM + b"my-pw-123\r\n")
    monkeypatch.setenv("MINDIE_ASKPASS_SECRET_FILE", str(sec_file))
    askpass = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-B",
                "-c",
                "from mindie_agent.remote.auth import askpass_main; raise SystemExit(askpass_main())",
                "ops@192.0.2.62's password:",
            ),
            cwd=Path(__file__).resolve().parents[2],
            deadline=Deadline.from_timeout(5),
        )
    )
    assert askpass.outcome is OutcomeState.SUCCEEDED and askpass.exit_code == 0, askpass.stderr
    assert askpass.stdout == b"my-pw-123" + os.linesep.encode("ascii")


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Uses a POSIX shell as the local SSH transport")
def test_bug62_remote_cli_strips_bom_from_commands_but_preserves_written_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.remote import cli as remote_cli
    from mindie_agent.remote.ssh_pool import RpcConnectionPool
    from mindie_agent.remote.subreaper_daemon import uds_call

    ssh = tmp_path / "ssh"
    ssh.write_text('#!/bin/sh\nfor arg do command=$arg; done\nexec /bin/sh -c "$command"\n', encoding="utf-8")
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    run_dir = tmp_path / "run"
    monkeypatch.setenv("MINDIE_SUBREAPER_RUN_DIR", str(run_dir))
    monkeypatch.setenv("SUBREAPER_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("MINDIE_REMOTE_LOCK_DIR", str(tmp_path / "locks"))

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config_home = tmp_path / "config"
    config_home.mkdir()
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(config_home))
    machines = {
        "schema_version": "mindie-machines/2",
        "machines": {
            "bom-box": {
                "ssh_host": "192.0.2.63",
                "ssh_user": "ops",
                "root": str(workspace),
                "default_python": sys.executable,
            },
        },
    }
    (config_home / "machines.json").write_text(json.dumps(machines), encoding="utf-8")

    pool = RpcConnectionPool()

    def run_cli(*args: str) -> dict:
        status = remote_cli.main([*args, "--target", "bom-box", "--json"], pool=pool)
        output = capsys.readouterr()
        assert status == 0, output
        return json.loads(output.out)["payload"]

    try:
        patch_file = tmp_path / "fix.patch"
        patch_file.write_bytes(
            _BOM + b"*** Begin Patch\r\n*** Add File: patched.txt\r\n+patched\r\n*** End Patch\r\n",
        )
        run_cli("apply-patch", "--patch-file", str(patch_file))
        assert (workspace / "patched.txt").read_bytes() == b"patched\n"

        bash_file = tmp_path / "cmd.sh"
        bash_file.write_bytes(_BOM + b"printf 'bom command\\n'\r\n")
        result = run_cli("bash", "--content-file", str(bash_file), "--timeout-ms", "5000")
        assert result["exit_code"] == 0, result
        assert result["stdout"] == "bom command\n"

        write_file = tmp_path / "raw_bom.txt"
        write_file.write_bytes(_BOM + b"keep-bom")
        dest = workspace / "out.txt"
        run_cli("write", "--path", str(dest), "--content-file", str(write_file))
        assert dest.read_bytes() == write_file.read_bytes()
    finally:
        try:
            socket_path = run_dir / "daemon.sock"
            if socket_path.exists():
                uds_call(socket_path, {"op": "shutdown"}, timeout_s=2)
        finally:
            pool.close_all()


@pytest.mark.tier1
def test_bug81_utf8_bom_segment_sim_bridge_campaign_store_and_artifacts(tmp_path: Path) -> None:
    """Segment metadata, catalog, campaign, and artifact readers tolerate UTF-8 BOM."""
    from mindie_agent.core.artifacts import (
        read_active_campaign,
        read_run_manifest,
        resolve_run_manifest_path,
    )
    from mindie_agent.profiler.analyze.segment import load_steps_file
    from mindie_agent.profiler.bench.campaign_store import (
        BUCKET_INDEX_SCHEMA,
        CAMPAIGN_INDEX_SCHEMA,
        CampaignStore,
        load_training_manifest_freeze,
    )
    from mindie_agent.profiler.sim_export import sim_bridge_catalog as sbc

    # 1. profiler/analyze/segment.py: load_steps_file on BOM+CRLF steps.json
    steps_path = tmp_path / "steps.json"
    steps_path.write_bytes(
        _BOM
        + b'{"time_unit": "us", "steps": [{"step": 1, "start_us": 100, "end_us": 250}]}\r\n'
    )
    windows = load_steps_file(steps_path)
    assert len(windows) == 1 and windows[0].step == 1
    assert windows[0].start_ns == 100_000 and windows[0].end_ns == 250_000

    # 2. profiler/sim_export/sim_bridge_catalog.py: _read_json & _read_text on BOM+CRLF files
    meta_json = tmp_path / "meta.json"
    meta_json.write_bytes(_BOM + b'{"model": "qwen3-8b", "tp": 4}\r\n')
    assert sbc._read_json(meta_json) == {"model": "qwen3-8b", "tp": 4}
    env_file = tmp_path / "run.env"
    env_file.write_bytes(_BOM + b"export VLLM_TP=4\r\nHCCL_BUFFSIZE=200\r\n")
    assert sbc._parse_env(sbc._read_text(env_file)) == {"VLLM_TP": "4", "HCCL_BUFFSIZE": "200"}

    # 3. profiler/bench/campaign_store.py: training manifest, campaign_index.json, index.json, env_fingerprint.json
    tman = tmp_path / "training_manifest.json"
    tman.write_bytes(
        _BOM
        + b'{"canonical_key_digests": ["dig-1"], "geometry_keys": ["geom-1"]}\r\n'
    )
    sha, digests, geoms = load_training_manifest_freeze(tman)
    assert sha and "dig-1" in digests and "geom-1" in geoms

    store = CampaignStore(tmp_path / "camp")
    # Pre-seed BOM campaign_index.json before ensure_bucket triggers _register_bucket
    store.root.mkdir(exist_ok=True)
    (store.root / "campaign_index.json").write_bytes(
        _BOM + json.dumps({"schema": CAMPAIGN_INDEX_SCHEMA, "buckets": {"prev-env": {"sku": "A2"}}}).encode("utf-8")
    )
    env_rec = store.ensure_bucket(
        {
            "sku": "Ascend910_9362",
            "soc_arch": "ascend910_93",
            "cann_version": "8.3.0",
            "va_commit": "abc123",
            "driver_version": "24.1.0",
            "cache_partition": "default",
        }
    )
    env_id = str(env_rec["env_fingerprint_id"])
    # Verify prior bucket from BOM campaign_index.json survived _register_bucket merge
    merged_ci = json.loads((store.root / "campaign_index.json").read_text(encoding="utf-8"))
    assert "prev-env" in merged_ci["buckets"] and env_id in merged_ci["buckets"]

    # Rewrite bucket index.json and env_fingerprint.json with UTF-8 BOM + CRLF and reload
    bdir = store.bucket_dir(env_id)
    (bdir / "index.json").write_bytes(
        _BOM
        + json.dumps(
            {
                "schema": BUCKET_INDEX_SCHEMA,
                "env_fingerprint_id": env_id,
                "baseline_clock_mhz": None,
                "nominal_clock_mhz": None,
                "run_shards": [],
                "entries": {},
            }
        ).encode("utf-8")
        + b"\r\n"
    )
    (bdir / "env_fingerprint.json").write_bytes(
        _BOM + json.dumps(env_rec).encode("utf-8") + b"\r\n"
    )
    assert store.load_index(env_id)["env_fingerprint_id"] == env_id
    assert store.load_env(env_id)["env_fingerprint_id"] == env_id

    # 4. core/artifacts.py: read_run_manifest & read_active_campaign on BOM JSONs
    data_home = tmp_path / "data_home"
    mpath = resolve_run_manifest_path("exp-bom-81", data_home=data_home)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_bytes(
        _BOM
        + json.dumps(
            {
                "schema": "mindie-run-manifest/1",
                "exp_id": "exp-bom-81",
                "campaign_id": "camp-bom-81",
                "active_run_id": "run-1",
                "refs": [],
            }
        ).encode("utf-8")
    )
    man = read_run_manifest("exp-bom-81", data_home=data_home)
    assert man is not None and man.exp_id == "exp-bom-81" and man.campaign_id == "camp-bom-81"

    active_path = data_home / "runs" / "active-campaign.json"
    active_path.write_bytes(
        _BOM + b'{"exp_id": "exp-bom-81", "campaign_id": "camp-bom-81"}\r\n'
    )
    active = read_active_campaign(data_home=data_home)
    assert active == {"exp_id": "exp-bom-81", "campaign_id": "camp-bom-81"}
