# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 4 regression tests for W3-PATROL-003 (pure-stdlib remote slim-moe) and dbg triage UX."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from mindie_agent.core.safetensors_header import read_safetensors_header
from mindie_agent.debugger.cli import cmd_triage
from mindie_agent.debugger.slim_moe import (
    build_remote_slim_moe_script,
    slim_moe_checkpoint,
)
from mindie_agent.debugger.triage import triage_ascend_plog
from tests.debugger import run_remote_script


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + bytes(payload))


@pytest.mark.tier1
def test_w3_patrol_003_remote_slim_moe_pure_stdlib_single_and_sharded(tmp_path: Path) -> None:
    """Run the bundled checkpoint pipeline under isolated stdlib-only Python."""
    script_src = build_remote_slim_moe_script()

    single_in = tmp_path / "single_in"
    single_out = tmp_path / "single_out"
    single_in.mkdir()
    (single_in / "config.json").write_text(
        json.dumps({"num_routed_experts": 2, "num_experts_per_tok": 2}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    stacked_2 = b"\x11" * 8 + b"\x22" * 8
    router_2 = b"\x33" * 4 + b"\x44" * 4
    _write_safetensors(
        single_in / "model.safetensors",
        {
            "model.layers.0.mlp.shared_experts.w1.weight": ("U8", [4], b"\xaa" * 4),
            "model.layers.0.mlp.experts.0.w.weight": ("F32", [2], b"\x01" * 8),
            "model.layers.0.mlp.experts.1.w.weight": ("F32", [2], b"\x02" * 8),
            "model.layers.0.mlp.experts.w1_weight": ("U8", [2, 8], stacked_2),
            "model.layers.0.mlp.gate.weight": ("U8", [2, 4], router_2),
        },
        metadata={"format": "pt"},
    )
    proc_single = run_remote_script(script_src, {
        "input_dir": str(single_in), "output_dir": str(single_out), "target_routed_experts": 1,
    })
    assert proc_single.exit_code == 0, proc_single.stderr.decode(errors="replace")
    rep_single = json.loads(proc_single.stdout)
    assert rep_single["schema"] == "mindie-slim-moe/1"
    assert rep_single["executed_remotely"] is True
    assert rep_single["original_routed_experts"] == 2
    assert rep_single["target_routed_experts"] == 1
    assert rep_single["shards_processed"] == 1
    assert rep_single["shards_written"] == 1
    assert rep_single["tensors_kept"] == 4
    assert rep_single["tensors_sliced"] == 2
    assert rep_single["tensors_dropped"] == 1

    hdr_single = read_safetensors_header(single_out / "model.safetensors")
    by_name = {t.name: t for t in hdr_single.tensors}
    assert set(by_name) == {
        "model.layers.0.mlp.shared_experts.w1.weight",
        "model.layers.0.mlp.experts.0.w.weight",
        "model.layers.0.mlp.experts.w1_weight",
        "model.layers.0.mlp.gate.weight",
    }
    assert by_name["model.layers.0.mlp.experts.w1_weight"].shape == (1, 8)
    assert by_name["model.layers.0.mlp.gate.weight"].shape == (1, 4)
    assert dict(hdr_single.metadata) == {"format": "pt"}
    raw_single = (single_out / "model.safetensors").read_bytes()
    ds = 8 + hdr_single.header_bytes
    s0, e0 = by_name["model.layers.0.mlp.experts.w1_weight"].data_offsets
    assert raw_single[ds + s0 : ds + e0] == b"\x11" * 8
    cfg_single = json.loads((single_out / "config.json").read_text(encoding="utf-8"))
    assert cfg_single["num_routed_experts"] == 1
    assert cfg_single["num_experts_per_tok"] == 1

    # 3. Isolated `python -I -S` run on sharded/index 4-expert fixture & exact parity with local slim_moe.
    sharded_in = tmp_path / "sharded_in"
    sharded_remote_out = tmp_path / "sharded_remote_out"
    sharded_local_out = tmp_path / "sharded_local_out"
    sharded_in.mkdir()
    (sharded_in / "config.json").write_text(
        json.dumps(
            {
                "n_routed_experts": 4,
                "num_experts_per_tok": 4,
                "n_group": 4,
                "topk_group": 2,
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    shard1_tensors = {
        "model.layers.0.mlp.gate.weight": ("U8", [4, 4], b"".join(bytes([10 + i] * 4) for i in range(4))),
        "model.layers.0.mlp.experts.0.w.weight": ("U8", [8], b"\x50" * 8),
        "model.layers.0.mlp.experts.1.w.weight": ("U8", [8], b"\x51" * 8),
    }
    shard2_tensors = {
        "model.layers.0.mlp.experts.2.w.weight": ("U8", [8], b"\x52" * 8),
        "model.layers.0.mlp.experts.3.w.weight": ("U8", [8], b"\x53" * 8),
    }
    _write_safetensors(sharded_in / "model-00001-of-00002.safetensors", shard1_tensors)
    _write_safetensors(sharded_in / "model-00002-of-00002.safetensors", shard2_tensors)
    wmap = {
        **{k: "model-00001-of-00002.safetensors" for k in shard1_tensors},
        **{k: "model-00002-of-00002.safetensors" for k in shard2_tensors},
    }
    (sharded_in / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 48}, "weight_map": wmap}) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    def _run_isolated(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert target == "a3-sim"
        proc = run_remote_script(script, payload)
        if proc.exit_code != 0:
            raise RuntimeError(proc.stderr.decode(errors="replace"))
        return json.loads(proc.stdout)

    rep_remote = slim_moe_checkpoint(
        f"a3-sim:{sharded_in}",
        str(sharded_remote_out),
        target_routed_experts=2,
        chunk_bytes=8,
        remote_runner=_run_isolated,
    )
    rep_local = slim_moe_checkpoint(
        sharded_in,
        sharded_local_out,
        target_routed_experts=2,
        chunk_bytes=8,
    )
    assert rep_remote.executed_remotely is True
    assert rep_remote.shards_processed == rep_local.shards_processed == 2
    assert rep_remote.shards_written == rep_local.shards_written == 1
    assert rep_remote.tensors_kept == rep_local.tensors_kept == 3
    assert rep_remote.tensors_sliced == rep_local.tensors_sliced == 1
    assert rep_remote.tensors_dropped == rep_local.tensors_dropped == 2
    assert rep_remote.original_weight_bytes == rep_local.original_weight_bytes
    assert rep_remote.output_weight_bytes == rep_local.output_weight_bytes
    assert not (sharded_remote_out / "model-00002-of-00002.safetensors").exists()
    assert (sharded_remote_out / "model-00001-of-00002.safetensors").read_bytes() == (
        sharded_local_out / "model-00001-of-00002.safetensors"
    ).read_bytes()
    assert json.loads((sharded_remote_out / "config.json").read_text(encoding="utf-8")) == json.loads(
        (sharded_local_out / "config.json").read_text(encoding="utf-8")
    )
    idx_remote = json.loads((sharded_remote_out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    idx_local = json.loads((sharded_local_out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert idx_remote == idx_local

    # 4. Fail-fast non-dim-0 layout under `python -I -S` creates no output_dir.
    bad_in = tmp_path / "bad_in"
    bad_out = tmp_path / "bad_out"
    bad_in.mkdir()
    (bad_in / "config.json").write_text(
        json.dumps({"num_routed_experts": 4}), encoding="utf-8", newline="\n"
    )
    _write_safetensors(
        bad_in / "model.safetensors",
        {"model.layers.0.mlp.experts.w1_weight": ("U8", [8, 4], b"\x00" * 32)},
    )
    bad_payload = {"input_dir": str(bad_in), "output_dir": str(bad_out), "target_routed_experts": 2}
    with pytest.raises(ValueError, match="dim-0"):
        slim_moe_checkpoint(bad_in, bad_out, target_routed_experts=2)
    proc_bad = run_remote_script(script_src, bad_payload)
    assert proc_bad.exit_code == 1
    assert b"UnsupportedExpertLayoutError:" in proc_bad.stderr
    assert b"dim-0" in proc_bad.stderr
    assert not proc_bad.stdout
    assert not bad_out.exists()

    # 5. Remote output_dir target prefix matching vs mismatch.
    with pytest.raises(ValueError, match="does not match"):
        slim_moe_checkpoint(
            f"a3-sim:{sharded_in}",
            "other-host:/tmp/out",
            target_routed_experts=1,
            remote_runner=_run_isolated,
        )


@pytest.mark.tier0
def test_w4_dbg_triage_host_root_and_file_forwarding(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`dbg triage <host> --root/--file` forwards remote paths equivalently to `<host>:<remote_path>`."""
    log_dir = tmp_path / "remote_plogs"
    log_dir.mkdir()
    log_a = log_dir / "plog-rank0.log"
    log_b = log_dir / "plog-rank1.log"
    log_a.write_text(
        "2026-11-29 10:00:01.000 [ERROR] EA0000 NPU out of memory\n", encoding="utf-8", newline="\n"
    )
    log_b.write_text(
        "2026-11-29 10:00:02.000 [ERROR] EL0004 notify wait timeout\n",
        encoding="utf-8",
        newline="\n",
    )

    recorded: list[tuple[str, dict[str, Any]]] = []

    def _exec_remote(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        recorded.append((target, dict(payload)))
        proc = run_remote_script(script, payload)
        assert proc.exit_code == 0, proc.stderr.decode(errors="replace")
        return json.loads(proc.stdout)

    # 1. CLI `dbg triage <host> --root <remote_dir> --json`
    with patch("mindie_agent.debugger.triage._resolve_default_remote_runner", return_value=_exec_remote):
        rc_root = cmd_triage(["ascend-a3-host", "--root", str(log_dir), "--json"])
    assert rc_root == 0
    rep_root_env = json.loads(capsys.readouterr().out)
    assert rep_root_env["schema"] == "mindie.result/1"
    rep_root = rep_root_env["payload"]
    assert rep_root["executed_remotely"] is True
    assert rep_root["root_cause_category"] == "hbm_oom"
    assert rep_root["files_scanned"] == 2
    assert recorded[-1] == (
        "ascend-a3-host",
        {"path": str(log_dir), "latest": 32, "window_sec": 600},
    )

    # 2. CLI `dbg triage <host> --file <remote_file> --json` (equivalent to `<host>:<remote_file>`)
    with patch("mindie_agent.debugger.triage._resolve_default_remote_runner", return_value=_exec_remote):
        rc_file = cmd_triage(["ascend-a3-host", "--file", str(log_a), "--json"])
    assert rc_file == 0
    rep_file = json.loads(capsys.readouterr().out)["payload"]
    assert rep_file["executed_remotely"] is True
    assert rep_file["root_cause_code"] == "EA0000"
    assert rep_file["files_scanned"] == 1
    assert recorded[-1] == (
        "ascend-a3-host",
        {"path": str(log_a), "files": [str(log_a)], "latest": 32, "window_sec": 600},
    )

    # 3. Multi-file remote forwarding via `--file f1 --file f2`
    rep_multi = triage_ascend_plog(
        target_spec="ascend-a3-host",
        files=[str(log_a), str(log_b)],
        remote_runner=_exec_remote,
    )
    assert rep_multi.executed_remotely is True
    assert rep_multi.files_scanned == 2
    assert rep_multi.root_cause_category == "hbm_oom"
    assert recorded[-1][1]["files"] == [str(log_a), str(log_b)]

    # 4. Colon syntax `<host>:<remote_path>` continues to work identically
    rep_colon = triage_ascend_plog(
        target_spec=f"ascend-a3-host:{log_a}",
        remote_runner=_exec_remote,
    )
    assert rep_colon.executed_remotely is True
    assert rep_colon.root_cause_code == "EA0000"
    assert recorded[-1] == (
        "ascend-a3-host",
        {"path": str(log_a), "latest": 32, "window_sec": 600},
    )

    # 5. Local mode remains intact (`--root`, `--file`, and local positional path)
    assert cmd_triage(["--root", str(log_dir), "--json"]) == 0
    local_root = json.loads(capsys.readouterr().out)["payload"]
    assert local_root["executed_remotely"] is False
    assert local_root["root_cause_category"] == "hbm_oom"

    assert cmd_triage([str(log_a), "--json"]) == 0
    local_pos = json.loads(capsys.readouterr().out)["payload"]
    assert local_pos["executed_remotely"] is False
    assert local_pos["root_cause_code"] == "EA0000"

    # 6. Conflicting remote path specs fail cleanly with unified exit 2 (USAGE_ERROR)
    with patch("mindie_agent.debugger.triage._resolve_default_remote_runner", return_value=_exec_remote):
        assert cmd_triage([f"ascend-a3-host:{log_dir}", "--root", str(log_dir)]) == 2
        assert "Cannot combine" in capsys.readouterr().err
        assert cmd_triage(["ascend-a3-host", "--root", str(log_dir), "--file", str(log_a)]) == 2
        assert "Cannot combine" in capsys.readouterr().err
