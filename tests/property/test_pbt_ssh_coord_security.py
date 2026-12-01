# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Property-based business invariants for SSH, coordination, preflight, triage, and redaction.

Covers:
- RT-LIVE-007: CANN version.cfg parser skips comment headers and extracts marketing tags.
- RT-LIVE-008: ~/.ssh/config parser preserves Include/ProxyJump/ProxyCommand/spaces & guards cycles.
- P7 / rc3a P0-1: HostQueue SQLite lease state machine exclusivity, fencing, and terminal drain.
- Codex #26: check preflight rejects conflicting --target vs --model host before probing.
- RT-LIVE-015: debug triage --pid <nonexistent> returns structured PID_NOT_FOUND, never uncertain.
- P1-P8 / rc3b P2-6: Local, streaming PEM, outbound, DFX, diagnostics, and KB redaction invariants.
"""

from __future__ import annotations

import json
import os
import random
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.check import cli as check_cli
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import MachineRecord
from mindie_agent.coord.fleet_probe import (
    _parse_cann_info_section,
    parse_fleet_probe_output,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.redact import PemStreamState, redact_local, redact_outbound
from mindie_agent.debugger import cli as dbg_cli
from mindie_agent.debugger.triage import build_remote_triage_script
from mindie_agent.diagnostics.bundle_doctor import has_redaction_findings
from mindie_agent.knowledge.api import DistillProposal, UnitProvenance, UnitTriggers
from mindie_agent.knowledge.distill import redact_proposal_local
from mindie_agent.remote.target import (
    _load_ssh_config_blocks,
    _lookup_ssh_config_host,
    clear_caches,
    parse_ssh_config,
)
from mindie_agent.sim.dfx_trace import redact_dfx_text

from ._pbt import (
    for_all,
    gen_cann_version_cfg,
    gen_host_alias,
    gen_lease_state,
    gen_secrets_blob,
    gen_ssh_config,
)


def _synth_idle_npu_smi(num_dies: int) -> str:
    """Synthesize a clean multi-die Ascend A2 (910B4) npu-smi info table with 0 busy dies."""
    lines = [
        "+------------------------------------------------------------------------------------------------+",
        "| npu-smi 24.1.0                   Version: 24.1.0                                               |",
        "+---------------------------+---------------+----------------------------------------------------+",
        "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|",
        "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |",
        "+===========================+===============+====================================================+",
    ]
    for nid in range(num_dies):
        lines.append(
            f"| {nid:<5} 910B4               | OK            | 70.0        35                0    / 0             |"
        )
        lines.append(
            f"| 0                         | 0000:C1:{nid:02X}.0  | 0           0    / 0          0    / 65536         |"
        )
    lines.extend(
        [
            "+===========================+===============+====================================================+",
            "| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |",
            "+===========================+===============+====================================================+",
            "| No running processes found in NPU 0                                                            |",
            "+===========================+===============+====================================================+",
        ]
    )
    return "\n".join(lines) + "\n"


def _gen_cann_section(rng: random.Random) -> dict[str, Any]:
    base = gen_cann_version_cfg(rng)
    indent = " " * rng.randint(0, 3)
    comment_nums = [
        f"{rng.randint(1, 3)}.{rng.randint(0, 9)}",
        f"{rng.randint(1, 9)}.0",
    ]
    extra_comments = [
        f"{indent}# version: {comment_nums[0]}",
        f"{indent}# format_version={comment_nums[1]}",
        f"{indent}# cann_version: 1.0",
    ]
    rng.shuffle(extra_comments)
    driver_ready = rng.choice((True, False, None))
    lines = [*extra_comments, *base["content"].splitlines()]
    if driver_ready is True:
        lines.append("DRIVER_READY=1")
    elif driver_ready is False:
        lines.append("DRIVER_READY=0")
    return {
        "expected_tag": base["expected_tag"],
        "build": base["build"],
        "comment_nums": comment_nums,
        "driver_ready": driver_ready,
        "section_text": "\n".join(lines) + "\n",
    }


def _gen_ssh_include_scenario(rng: random.Random) -> dict[str, Any]:
    hosts: list[dict[str, Any]] = []
    seen_aliases: set[str] = set()
    while len(hosts) < 3:
        cfg = gen_ssh_config(rng)
        if cfg["alias"] in seen_aliases:
            continue
        seen_aliases.add(cfg["alias"])
        hosts.append(cfg)
    # Guarantee at least one entry exercises interior spaces in IdentityFile + ProxyJump or ProxyCommand.
    if rng.random() < 0.5:
        hosts[1]["identity_file"] = "/tmp/keys/my key dir/id ed25519"
        lines = [
            f"Host {hosts[1]['alias']}",
            f"  HostName {hosts[1]['hostname']}",
            f"  User {hosts[1]['user']}",
            f"  Port {hosts[1]['port']}",
            f'  IdentityFile "{hosts[1]["identity_file"]}"',
        ]
        if hosts[1]["proxy_jump"]:
            lines.append(f"  ProxyJump {hosts[1]['proxy_jump']}")
        if hosts[1]["proxy_command"]:
            lines.append(f"  ProxyCommand {hosts[1]['proxy_command']}")
        hosts[1]["config_text"] = "\n".join(lines) + "\n"
    return {
        "root_host": hosts[0],
        "inc_a_host": hosts[1],
        "inc_b_host": hosts[2],
    }


def _gen_preflight_conflict_pair(rng: random.Random) -> dict[str, Any]:
    target_a = "local" if rng.random() < 0.25 else gen_host_alias(rng)
    target_b = gen_host_alias(rng)
    while target_b == target_a:
        target_b = gen_host_alias(rng)
    model_name = rng.choice(("qwen3-32b", "deepseek-r1", "llama3-70b", "qwen2.5-72b"))
    return {
        "target_a": target_a,
        "target_b": target_b,
        "model_path": f"/models/{model_name}",
    }


def _gen_nonexistent_pid_case(rng: random.Random) -> dict[str, Any]:
    pid = rng.randint(4_000_000, 9_999_999)
    log_line = rng.choice(
        (
            "2026-11-30 10:00:01.000 [ERROR] EZ9999 Inner Error on rank_id: 0\n",
            "2026-11-30 10:00:02.000 [ERROR] 507015 AICORE_ERROR err_type=0x10\n",
            "2026-11-30 10:00:03.000 [ERROR] EA0000 NPU out of memory\n",
            "2026-11-30 10:00:04.000 [INFO] normal startup completed\n",
        )
    )
    return {"pid": pid, "log_line": log_line}


def _gen_redaction_case(rng: random.Random) -> dict[str, Any]:
    blob = gen_secrets_blob(rng)
    pem_idx = blob["text"].find("-----BEGIN")
    split_pos = rng.randint(pem_idx + 1, len(blob["text"]) - 1)
    return {**blob, "split_pos": split_pos}


def _no_shrink(_value: Any) -> tuple[Any, ...]:
    return ()


@pytest.mark.tier0
def test_pbt_rt_live_007_cann_version_cfg_never_returns_comment_headers() -> None:
    """RT-LIVE-007: Arbitrary comment headers never shadow runtime_running_version=[build:tag]."""
    machine = MachineRecord(
        alias="ascend-a2-pbt",
        ssh_host="192.0.2.10",
        ssh_user="root",
        machine_type="A2",
    )

    def _prop(sample: dict[str, Any]) -> None:
        section_text: str = sample["section_text"]
        expected_tag: str = sample["expected_tag"]

        parsed_ver, driver_ready = _parse_cann_info_section(section_text)
        assert parsed_ver == expected_tag, f"Expected {expected_tag!r}, got {parsed_ver!r}"
        assert parsed_ver != "1.0"
        assert parsed_ver not in sample["comment_nums"]
        assert driver_ready is sample["driver_ready"]

        probe_out = f"===NPU_SMI===\n===NPU_SMI_RC===0\n===CANN_INFO===\n{section_text}"
        host_res = parse_fleet_probe_output(machine, probe_out)
        assert host_res.cann_version == expected_tag
        assert host_res.driver_ready is sample["driver_ready"]

    for_all(_gen_cann_section, _prop, examples=50, name="rt_live_007_cann_version_cfg")


@pytest.mark.tier1
def test_pbt_rt_live_008_ssh_config_include_cycles_proxy_and_spaced_identity(
    tmp_path: Path,
) -> None:
    """RT-LIVE-008: ~/.ssh/config Include cycles terminate cleanly and preserve Proxy/IdentityFile."""
    counter = [0]

    def _prop(sample: dict[str, Any]) -> None:
        idx = counter[0]
        counter[0] += 1
        clear_caches()

        ssh_dir = tmp_path / f"ssh_{idx}"
        conf_d = ssh_dir / "conf.d"
        conf_d.mkdir(parents=True, exist_ok=True)

        root_host = sample["root_host"]
        inc_a = sample["inc_a_host"]
        inc_b = sample["inc_b_host"]

        # Circular includes MUST fail-closed with RemoteError instead of silently truncating.
        (conf_d / "a.conf").write_text(
            "Include conf.d/b.conf\n"
            "Include conf.d/a.conf\n"
            f"{inc_a['config_text']}",
            encoding="utf-8",
        )
        (conf_d / "b.conf").write_text(
            "Include conf.d/a.conf\n"
            "Include config\n"
            f"{inc_b['config_text']}",
            encoding="utf-8",
        )
        root_cfg = ssh_dir / "config"
        root_cfg.write_text(
            f"{root_host['config_text']}\nInclude conf.d/*.conf\n",
            encoding="utf-8",
        )
        from mindie_agent.remote.api import RemoteError
        with pytest.raises(RemoteError) as exc_inc:
            _load_ssh_config_blocks(root_cfg)
        assert exc_inc.value.code == "ssh_config_include_failed"

        # Non-cyclic Include DAG (config -> conf.d/*.conf, b -> a) preserves all hosts, Proxy, IdentityFile.
        (conf_d / "a.conf").write_text(f"{inc_a['config_text']}", encoding="utf-8")
        (conf_d / "b.conf").write_text(f"{inc_b['config_text']}", encoding="utf-8")
        clear_caches()
        blocks = _load_ssh_config_blocks(root_cfg)
        parsed = parse_ssh_config(ssh_config_path=root_cfg)

        for expected in (root_host, inc_a, inc_b):
            alias = expected["alias"]
            assert alias in parsed, f"Missing parsed alias {alias!r} in {sorted(parsed)}"
            entry = parsed[alias]
            direct = _lookup_ssh_config_host(alias, blocks)
            assert direct == entry
            assert entry["hostname"] == expected["hostname"]
            assert entry["user"] == expected["user"]
            assert entry["port"] == str(expected["port"])
            assert entry["identityfile"] == expected["identity_file"]
            if expected["proxy_jump"] is not None:
                assert entry.get("proxyjump") == expected["proxy_jump"]
            else:
                assert "proxyjump" not in entry
            if expected["proxy_command"] is not None:
                assert entry.get("proxycommand") == expected["proxy_command"]
            else:
                assert "proxycommand" not in entry

    try:
        for_all(_gen_ssh_include_scenario, _prop, examples=40, name="rt_live_008_ssh_config")
    finally:
        clear_caches()


@pytest.mark.tier1
def test_pbt_p7_host_queue_lease_exclusivity_fencing_and_drain(tmp_path: Path) -> None:
    """P7 / rc3a P0-1: HostQueue SQLite never double-allocates dies, rejects stale fences/epochs, and drains."""
    prot_file = tmp_path / "protected_regular"
    prot_file.write_text("2\n", encoding="utf-8")
    counter = [0]

    def _prop(sample: dict[str, Any]) -> None:
        idx = counter[0]
        counter[0] += 1
        num_dies: int = sample["num_dies"]
        hq_dir = tmp_path / f"hq_{idx}"
        npu_text = _synth_idle_npu_smi(num_dies)
        now = 10_000.0
        epoch: str | None = None
        seen_fences: dict[str, int] = {}
        released_fences: list[tuple[str, int]] = []
        max_fence = 0

        def _call(req: dict[str, Any]) -> dict[str, Any]:
            return hqr.handle_request(
                {"protocol_version": 2, "host_state_dir": str(hq_dir), **req},
                now=now,
                npu_smi_text=npu_text,
                listening_ports=[],
                protected_regular_path=str(prot_file),
            )

        def _check_invariants() -> dict[str, Any]:
            st = _call({"action": "status"})
            assert st["ok"] is True
            allocated: list[int] = []
            active_fences: list[int] = []
            for lease in st["leases"]:
                if lease["state"] in ("active", "orphaned_busy"):
                    phys = lease["allowed_phy_ids"]
                    assert all(0 <= p < num_dies for p in phys)
                    allocated.extend(phys)
                    assert lease["fence_token"] >= 1
                    active_fences.append(lease["fence_token"])
            assert len(allocated) == len(set(allocated)), (
                f"Double-allocated physical NPU dies across active leases: {allocated}"
            )
            assert len(active_fences) == len(set(active_fences)), (
                f"Duplicate active fence tokens: {active_fences}"
            )
            return st

        for step in sample["ops"]:
            op = step["op"]
            if op == "acquire":
                res = _call(
                    {
                        "action": "submit-acquire",
                        "owner": step["holder"],
                        "mode": "exclusive",
                        "requested_count": step["count"],
                        "heartbeat_ttl_s": float(step["ttl_s"]),
                        "queue_ttl_s": 3600.0,
                        "expected_epoch": epoch or "auto",
                    }
                )
                assert res["ok"] is True, res
                epoch = res["coordination_epoch"]
                lease = res["lease"]
                if lease["state"] == "active":
                    ft = int(lease["fence_token"])
                    assert ft > max_fence
                    max_fence = ft
                    seen_fences[lease["lease_id"]] = ft
            elif op == "renew":
                st = _check_invariants()
                actives = [lv for lv in st["leases"] if lv["state"] == "active"]
                if actives:
                    target = actives[step["step"] % len(actives)]
                    res = _call(
                        {
                            "action": "heartbeat",
                            "lease_id": target["lease_id"],
                            "fence_token": target["fence_token"],
                            "expected_epoch": epoch,
                            "expected_phy_ids": target["allowed_phy_ids"],
                        }
                    )
                    if now <= float(target["expires_at"]):
                        assert res["ok"] is True, res
                        assert float(res["lease"]["expires_at"]) >= now
                    else:
                        assert res["ok"] is False
                        assert res["error_code"] == "lease_expired"
            elif op == "expire":
                now += float(step["advance_s"])
                res = _call({"action": "housekeep"})
                assert res["ok"] is True, res
                epoch = res["coordination_epoch"]
                st_after = _check_invariants()
                for lv in st_after["leases"]:
                    if lv["state"] == "active" and lv["lease_id"] not in seen_fences:
                        ft = int(lv["fence_token"])
                        assert ft > max_fence
                        max_fence = ft
                        seen_fences[lv["lease_id"]] = ft
            elif op == "release":
                st = _check_invariants()
                live = [lv for lv in st["leases"] if lv["state"] in ("active", "queued")]
                if live:
                    target = live[step["step"] % len(live)]
                    req_rel: dict[str, Any] = {
                        "action": "release",
                        "lease_id": target["lease_id"],
                        "quiet": True,
                        "expected_epoch": epoch,
                    }
                    if target["state"] == "active":
                        req_rel["fence_token"] = target["fence_token"]
                    res = _call(req_rel)
                    assert res["ok"] is True, res
                    assert res["lease"]["state"] == "released"
                    if int(target["fence_token"]) > 0:
                        released_fences.append((target["lease_id"], int(target["fence_token"])))
                    st_after = _check_invariants()
                    for lv in st_after["leases"]:
                        if lv["state"] == "active" and lv["lease_id"] not in seen_fences:
                            ft = int(lv["fence_token"])
                            assert ft > max_fence
                            max_fence = ft
                            seen_fences[lv["lease_id"]] = ft
            elif op == "stale_fence":
                st = _check_invariants()
                actives = [lv for lv in st["leases"] if lv["state"] == "active"]
                if actives:
                    target = actives[0]
                    bad_ft = int(target["fence_token"]) - 1
                    hb_bad = _call(
                        {
                            "action": "heartbeat",
                            "lease_id": target["lease_id"],
                            "fence_token": bad_ft,
                            "expected_epoch": epoch,
                        }
                    )
                    assert hb_bad["ok"] is False
                    assert hb_bad["error_code"] == "fence_mismatch"
                    rel_bad = _call(
                        {
                            "action": "release",
                            "lease_id": target["lease_id"],
                            "fence_token": bad_ft,
                            "quiet": True,
                            "expected_epoch": epoch,
                        }
                    )
                    assert rel_bad["ok"] is False
                    assert rel_bad["error_code"] == "fence_mismatch"
                if released_fences:
                    old_lid, old_ft = released_fences[-1]
                    stale_hb = _call(
                        {
                            "action": "heartbeat",
                            "lease_id": old_lid,
                            "fence_token": old_ft,
                            "expected_epoch": epoch,
                        }
                    )
                    assert stale_hb["ok"] is False
                    assert stale_hb["error_code"] == "fence_mismatch"
                if epoch is not None:
                    wrong_ep = _call(
                        {
                            "action": "submit-acquire",
                            "owner": step["holder"],
                            "mode": "exclusive",
                            "requested_count": 1,
                            "expected_epoch": "stale-epoch-00000000",
                        }
                    )
                    assert wrong_ep["ok"] is False
                    assert wrong_ep["error_code"] == "epoch_mismatch"

            _check_invariants()

        # Drain all remaining active/queued/orphaned_busy leases and verify active == 0.
        for _ in range(32):
            st = _check_invariants()
            remaining = [
                lv for lv in st["leases"] if lv["state"] in ("active", "queued", "orphaned_busy")
            ]
            if not remaining:
                break
            lv = remaining[0]
            if lv["state"] == "orphaned_busy":
                res = _call({"action": "reclaim", "lease_id": lv["lease_id"], "force": True})
            else:
                req_d: dict[str, Any] = {
                    "action": "release",
                    "lease_id": lv["lease_id"],
                    "quiet": True,
                    "expected_epoch": epoch,
                }
                if lv["state"] == "active":
                    req_d["fence_token"] = lv["fence_token"]
                res = _call(req_d)
            assert res["ok"] is True, res

        final_st = _check_invariants()
        active_after = [lv for lv in final_st["leases"] if lv["state"] == "active"]
        queued_after = [lv for lv in final_st["leases"] if lv["state"] == "queued"]
        assert len(active_after) == 0
        assert len(queued_after) == 0
        assert final_st["ports"] == []

    for_all(gen_lease_state, _prop, examples=35, name="p7_host_queue_lease_state_machine")


@pytest.mark.tier0
def test_pbt_codex_26_check_preflight_rejects_conflicting_targets_before_probe(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Codex #26: check preflight --target A --model B:/path always exits 2 before probing either host."""

    def _prop(sample: dict[str, Any]) -> None:
        capsys.readouterr()
        rc = check_cli.main(
            [
                "preflight",
                "--target",
                sample["target_a"],
                "--model",
                f"{sample['target_b']}:{sample['model_path']}",
                "--json",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 2, f"Expected exit 2, got {rc} (stdout={captured.out!r})"
        assert captured.err == "", f"Unexpected stderr under --json: {captured.err!r}"
        doc = json.loads(captured.out)
        assert doc["is_error"] is True
        assert doc["exit_code"] == 2
        assert doc["error_code"] == "CONFLICTING_TARGET_SELECTORS"
        assert doc["submission"] == "not_sent"
        assert doc["effect_state"] == "not_applied"
        assert doc["reportable"] is False
        assert isinstance(doc["input_repair"], list) and len(doc["input_repair"]) >= 1

    for_all(
        _gen_preflight_conflict_pair,
        _prop,
        examples=50,
        name="codex_26_preflight_target_conflict",
    )


@pytest.mark.tier1
def test_pbt_rt_live_015_dbg_triage_nonexistent_pid_never_crashes_or_marks_uncertain(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RT-LIVE-015: dbg triage --file <log> --pid <nonexistent> returns PID_NOT_FOUND, reportable=False."""
    log_file = tmp_path / "plog_sample.log"
    remote_ns: dict[str, Any] = {}
    exec(compile(build_remote_triage_script(), "<remote_triage>", "exec"), remote_ns)
    run_remote_triage = remote_ns["run"]

    def _prop(sample: dict[str, Any]) -> None:
        pid = sample["pid"]
        if Path(f"/proc/{pid}").exists():
            return
        log_file.write_text(sample["log_line"], encoding="utf-8")
        capsys.readouterr()

        rc = dbg_cli.cmd_triage(["--file", str(log_file), "--pid", str(pid), "--json"])
        captured = capsys.readouterr()
        assert rc == 1
        assert captured.err == ""
        doc = json.loads(captured.out)
        assert doc["is_error"] is True
        assert doc["error_code"] == "PID_NOT_FOUND"
        assert doc["submission"] != "uncertain"
        assert doc["submission"] == "not_sent"
        assert doc["effect_state"] == "not_applied"
        assert doc["reportable"] is False

        # Remote triage helper also handles missing /proc/<pid> cleanly without FileNotFoundError.
        remote_res = run_remote_triage({"files": [str(log_file)], "pid": pid, "proc_root": str(tmp_path / "empty_proc")})
        remote_audit = remote_res["proc_audit"]
        assert remote_audit["pid"] == pid
        assert remote_audit["env_drift_warnings"]

    for_all(
        _gen_nonexistent_pid_case,
        _prop,
        examples=40,
        name="rt_live_015_dbg_triage_nonexistent_pid",
    )


@pytest.mark.tier1
def test_pbt_p1_p8_redaction_zero_leaks_and_rfc5737_preservation(tmp_path: Path) -> None:
    """P1-P8 / rc3b P2-6: Local, streaming PEM, DFX, diagnostics, KB, and outbound redactors leak 0 secrets."""

    def _prop_in_memory(sample: dict[str, Any]) -> None:
        text: str = sample["text"]
        must_redact: list[str] = sample["must_redact"]
        must_preserve: list[str] = sample["must_preserve"]

        # 1. core.redact.redact_local (single pass + idempotence)
        res, _ = redact_local(text)
        redacted = res.redacted_text
        for secret in must_redact:
            assert secret not in redacted, f"redact_local leaked secret {secret!r}"
        for keep in must_preserve:
            assert keep in redacted, f"redact_local clobbered whitelisted value {keep!r}"
        res2, _ = redact_local(redacted)
        assert res2.findings == ()
        assert res2.redacted_text == redacted

        # 2. Cross-chunk line-streaming PEM state machine (line-by-line chunks)
        st = PemStreamState()
        stream_parts: list[str] = []
        for chunk in text.splitlines(keepends=True):
            chunk_res, st = redact_local(chunk, pem_state=st)
            stream_parts.append(chunk_res.redacted_text)
        if st.carry_tail and not st.in_pem_block:
            rt, _ = redact_local(st.carry_tail, pem_state=None)
            stream_parts.append(rt.redacted_text)
        streamed = "".join(stream_parts)
        assert st.in_pem_block is False
        for secret in must_redact:
            assert secret not in streamed, f"line-stream redact_local leaked secret {secret!r}"
        for keep in must_preserve:
            assert keep in streamed, f"line-stream redact_local clobbered {keep!r}"

        # 3. mindie_sim.dfx_trace.redact_dfx_text (private IPv4 + rack hostname scope)
        dfx_clean = redact_dfx_text(text)
        for net_secret in must_redact[:3]:  # priv_ip, lan_ip, rackNN
            assert net_secret not in dfx_clean, f"redact_dfx_text leaked {net_secret!r}"
        for keep in must_preserve:
            assert keep in dfx_clean, f"redact_dfx_text clobbered {keep!r}"

        # 4. diagnostics.bundle_doctor.has_redaction_findings
        assert has_redaction_findings(text) is True
        assert has_redaction_findings(redacted) is False

        # 5. knowledge.distill.redact_proposal_local
        proposal = DistillProposal(
            unit_id="unit-pbt-redact-check",
            node_path="vllm-ascend",
            tier="L2",
            category="troubleshooting",
            evidence_strength="empirical_run",
            title=f"Incident {must_redact[2]}",
            summary=f"Peer {must_redact[0]} doc {must_preserve[0]}",
            conditions={"cann": must_preserve[2], "peer_ip": must_redact[1]},
            triggers=UnitTriggers(
                error_signatures=(f"err {must_redact[3]}",),
                keywords=(must_preserve[2],),
            ),
            inherits_from=(),
            provenance=UnitProvenance(source_type="incident_log", source_locator="local-test"),
            body=text,
        )
        red_prop, hits, blocked = redact_proposal_local(proposal)
        assert hits >= len(must_redact)
        assert blocked is False
        prop_blob = "\n".join(
            [
                red_prop.title,
                red_prop.summary,
                json.dumps(dict(red_prop.conditions)),
                *red_prop.triggers.error_signatures,
                red_prop.body,
            ]
        )
        for secret in must_redact:
            assert secret not in prop_blob, f"redact_proposal_local leaked {secret!r}"
        for keep in must_preserve:
            assert keep in red_prop.body, f"redact_proposal_local clobbered {keep!r}"

    for_all(
        _gen_redaction_case,
        _prop_in_memory,
        examples=50,
        name="p1_p8_redaction_in_memory",
        shrink=_no_shrink,
    )

    # 6. core.redact.redact_outbound: both fail-closed (missing gitleaks) and dual-layer pass (stub >= 8.30.1)
    stub_gl = tmp_path / "stub_gitleaks.py"
    stub_gl.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if len(sys.argv) > 1 and sys.argv[1] == 'version':\n"
        "    print('8.30.1')\n"
        "    raise SystemExit(0)\n"
        "print('[]')\n"
        "raise SystemExit(0)\n",
        encoding="utf-8",
    )
    stub_gl.chmod(stub_gl.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    out_idx = [0]

    def _prop_outbound(sample: dict[str, Any]) -> None:
        i = out_idx[0]
        out_idx[0] += 1
        src_file = tmp_path / f"outbound_{i}.log"
        src_file.write_text(sample["text"], encoding="utf-8")

        # Fail-closed when gitleaks is missing: blocked=True AND redacted_text has 0 leaks.
        missing_bin = tmp_path / "nonexistent_gitleaks"
        res_fc = redact_outbound([src_file], gitleaks_bin=missing_bin, deadline=Deadline.from_timeout(10.0))
        assert len(res_fc) == 1
        assert res_fc[0].blocked is True
        assert res_fc[0].block_reason and "gitleaks_missing" in res_fc[0].block_reason
        for secret in sample["must_redact"]:
            assert secret not in res_fc[0].redacted_text
        for keep in sample["must_preserve"]:
            assert keep in res_fc[0].redacted_text

        # With valid gitleaks >= 8.30.1 on POSIX, dual-layer succeeds cleanly after Layer 1 scrubs all secrets.
        if i < 3 and os.name == "posix":
            res_ok = redact_outbound([src_file], gitleaks_bin=stub_gl, deadline=Deadline.from_timeout(15.0))
            assert len(res_ok) == 1
            assert res_ok[0].blocked is False, res_ok[0].block_reason
            assert res_ok[0].gitleaks_version == "8.30.1"
            for secret in sample["must_redact"]:
                assert secret not in res_ok[0].redacted_text
            for keep in sample["must_preserve"]:
                assert keep in res_ok[0].redacted_text

    for_all(
        gen_secrets_blob,
        _prop_outbound,
        examples=10,
        name="p1_p8_redaction_outbound",
        shrink=_no_shrink,
    )


@pytest.mark.tier0
def test_pbt_pem_stream_arbitrary_byte_split_never_leaks_private_key() -> None:
    """PBT-NEW-001 (core/redact.py:129): Cross-chunk PEM streaming must not leak on -----B..-----BEGI splits."""

    def _prop(sample: dict[str, Any]) -> None:
        text: str = sample["text"]
        split_pos: int = sample["split_pos"]
        st = PemStreamState()
        r1, st = redact_local(text[:split_pos], pem_state=st)
        r2, st = redact_local(text[split_pos:], pem_state=st)
        tail = ""
        if st.carry_tail and not st.in_pem_block:
            rt, _ = redact_local(st.carry_tail, pem_state=None)
            tail = rt.redacted_text
        streamed = r1.redacted_text + r2.redacted_text + tail
        assert st.in_pem_block is False
        for secret in sample["must_redact"]:
            assert secret not in streamed, (
                f"streaming redact_local leaked {secret!r} at split_pos={split_pos} "
                f"(left_tail={text[:split_pos][-12:]!r} | right_head={text[split_pos:][:12]!r})"
            )

    for_all(
        _gen_redaction_case,
        _prop,
        examples=50,
        name="pbt_new_001_pem_stream_partial_tail",
        shrink=_no_shrink,
    )


@pytest.mark.tier1
def test_pbt_p1_8_failed_probe_never_leaves_stale_capacity_eligible(tmp_path: Path) -> None:
    """PBT (P1-8): Failed/unreachable probes NEVER leave stale host capacity eligible via registry or snapshot."""
    from mindie_agent.coord.api import FleetProbeSnapshot, HardwareSummary, HostProbeResult
    from mindie_agent.coord.fleet_probe import persist_probe_metadata_to_machines
    from mindie_agent.coord.machines import load_machines, upsert_machine
    from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
    from mindie_agent.offload.router import (
        LocalProbeSnapshot,
        OffloadRoutingError,
        machines_to_candidates,
        route_workload,
        select_cpu_offload_host,
    )

    counter = 0

    def _gen_case(rng: random.Random) -> dict[str, Any]:
        nonlocal counter
        counter += 1
        alias = f"node-{counter}-{gen_host_alias(rng)}"
        total_gib = rng.choice((64, 128, 256, 512, 1024))
        avail_gib = rng.randint(64, total_gib)
        cores = rng.choice((32, 64, 96, 128, 192))
        err_code = rng.choice(("probe_ssh_failed", "probe_deadline_exceeded", "probe_transport_error"))
        include_healthy_backup = rng.random() < 0.5
        return {
            "idx": counter,
            "alias": alias,
            "cores": cores,
            "total_mb": total_gib * 1024,
            "avail_mb": avail_gib * 1024,
            "error_code": err_code,
            "include_healthy_backup": include_healthy_backup,
        }

    def _prop(case: dict[str, Any]) -> None:
        mpath = tmp_path / f"machines_{case['idx']}.json"
        rec_fail = MachineRecord(
            alias=case["alias"],
            ssh_host=f"10.10.{case['idx'] % 250}.1",
            hardware=HardwareSummary(
                machine_type="A2",
                soc_name="910B4",
                npu_count=8,
                die_count=8,
                hbm_per_die_mb=65536,
                cpu_cores=case["cores"],
                memory_total_mb=case["total_mb"],
                memory_avail_mb=case["avail_mb"],
            ),
            tags=("os:linux", "c11_cached"),
        )
        upsert_machine(rec_fail, path=mpath)
        backup_alias = f"healthy-{case['idx']}"
        if case["include_healthy_backup"]:
            rec_ok = MachineRecord(
                alias=backup_alias,
                ssh_host=f"10.10.{case['idx'] % 250}.2",
                hardware=HardwareSummary(
                    machine_type="A2",
                    soc_name="910B4",
                    npu_count=8,
                    die_count=8,
                    hbm_per_die_mb=65536,
                    cpu_cores=32,
                    memory_total_mb=128 * 1024,
                    memory_avail_mb=96 * 1024,
                ),
                tags=("os:linux",),
            )
            upsert_machine(rec_ok, path=mpath)

        reg = load_machines(path=mpath)
        fail_res = HostProbeResult(
            alias=rec_fail.alias,
            canonical_host_id=rec_fail.canonical_host_id,
            reachable=False,
            probed_at="2026-11-30T05:00:00Z",
            latency_ms=120,
            error_code=case["error_code"],
            error_message="probe failed",
        )
        from datetime import UTC, datetime
        fresh_ts = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        snap_hosts: list[HostProbeResult] = [fail_res]
        backup_live: list[HostProbeResult] = []
        if case["include_healthy_backup"]:
            ok_probe = HostProbeResult(
                alias=backup_alias,
                canonical_host_id=rec_ok.canonical_host_id,
                reachable=True,
                probed_at=fresh_ts,
                latency_ms=20,
                hardware=rec_ok.hardware,
            )
            snap_hosts.append(ok_probe)
            backup_live.append(ok_probe)
        snap = FleetProbeSnapshot(
            probed_at=fresh_ts,
            from_cache=False,
            cache_age_s=0.0,
            deadline_exceeded=case["error_code"] == "probe_deadline_exceeded",
            hosts=tuple(snap_hosts),
        )

        # (1) Overlay path without waiting for disk persist: failed host MUST be ineligible.
        overlaid = machines_to_candidates(reg, probe_snapshot=snap)
        picked_snap, _ = select_cpu_offload_host(overlaid)
        if case["include_healthy_backup"]:
            assert picked_snap is not None and picked_snap.host_id == backup_alias
        else:
            assert picked_snap is None

        # (2) Disk persist path: failed probe MUST persist unreachable + clear stale memory_avail_mb.
        errs = persist_probe_metadata_to_machines((fail_res,), registry=reg)
        assert errs == ()
        reloaded = load_machines(path=mpath)
        persisted = reloaded.get(rec_fail.alias)
        assert persisted is not None
        assert "unreachable" in persisted.tags
        assert persisted.hardware is not None and persisted.hardware.memory_avail_mb is None

        picked_disk, _ = select_cpu_offload_host(machines_to_candidates(reloaded, probe_snapshot=backup_live))
        if case["include_healthy_backup"]:
            assert picked_disk is not None and picked_disk.host_id == backup_alias
        else:
            assert picked_disk is None

        # (3) Explicit routing to failed host MUST raise TARGET_HOST_UNREACHABLE.
        p_exp = OffloadPolicy(
            tier=WorkloadTier.T1,
            command_domain="sim",
            command_name="solve",
            target=rec_fail.alias,
            work_units=2,
        )
        with pytest.raises(OffloadRoutingError) as exp_exc:
            route_workload(p_exp, local_probe=LocalProbeSnapshot(16, 64.0, 48.0, True, True), machines=reloaded)
        assert exp_exc.value.error_code == "TARGET_HOST_UNREACHABLE"

    for_all(
        _gen_case,
        _prop,
        examples=30,
        name="pbt_p1_8_failed_probe_never_stale_eligible",
        shrink=_no_shrink,
    )


@pytest.mark.tier0
def test_pbt_p1_8_low_available_ram_excluded_despite_huge_total_ram() -> None:
    """PBT (P1-8): Hosts with low observed available RAM are excluded even with huge total RAM; total RAM breaks ties."""
    from mindie_agent.offload.router import (
        MIN_REMOTE_AVAIL_RAM_GIB,
        RemoteHostCandidate,
        select_cpu_offload_host,
    )

    def _gen_case(rng: random.Random) -> dict[str, Any]:
        huge_total = float(rng.choice((128, 256, 512, 1024, 2048)))
        low_avail = round(rng.uniform(0.0, MIN_REMOTE_AVAIL_RAM_GIB - 0.1), 2)
        huge_cores = rng.choice((32, 64, 128, 256))
        healthy_total = float(rng.choice((96, 128, 256)))
        healthy_avail = round(rng.uniform(64.0, healthy_total), 2)
        tie_avail = float(rng.choice((64, 96, 128)))
        tie_total_small = tie_avail + float(rng.choice((16, 32, 64)))
        tie_total_big = tie_total_small + float(rng.choice((64, 128, 256)))
        return {
            "huge_total": huge_total,
            "low_avail": low_avail,
            "huge_cores": huge_cores,
            "healthy_total": healthy_total,
            "healthy_avail": healthy_avail,
            "tie_avail": tie_avail,
            "tie_total_small": tie_total_small,
            "tie_total_big": tie_total_big,
            "local_cores": rng.choice((4, 8, 10)),
            "local_ram": float(rng.choice((8, 16, 32))),
        }

    def _prop(case: dict[str, Any]) -> None:
        pressured = RemoteHostCandidate(
            host_id="a-huge-pressured",
            ssh_host="198.51.100.1",
            cpu_cores=case["huge_cores"],
            ram_gib=case["huge_total"],
            available_ram_gib=case["low_avail"],
            c11_accel_cached=True,
        )
        # Alone -> NEVER eligible regardless of huge total RAM or core count!
        picked_alone, _ = select_cpu_offload_host(
            (pressured,),
            local_cores=case["local_cores"],
            local_ram_gib=case["local_ram"],
        )
        assert picked_alone is None, f"Low-avail host selected: {case}"

        # Paired with smaller-total healthy host -> healthy host ALWAYS wins!
        healthy = RemoteHostCandidate(
            host_id="z-healthy-smaller-total",
            ssh_host="192.0.2.2",
            cpu_cores=32,
            ram_gib=case["healthy_total"],
            available_ram_gib=case["healthy_avail"],
            c11_accel_cached=False,
        )
        picked_pair, _ = select_cpu_offload_host(
            (pressured, healthy),
            local_cores=case["local_cores"],
            local_ram_gib=case["local_ram"],
        )
        assert picked_pair is not None and picked_pair.host_id == healthy.host_id

        # Equal observed available RAM + cores -> total RAM breaks tie deterministically!
        tie_small = RemoteHostCandidate(
            host_id="a-tie-small-total",
            ssh_host="192.0.2.3",
            cpu_cores=64,
            ram_gib=case["tie_total_small"],
            available_ram_gib=case["tie_avail"],
            c11_accel_cached=True,
        )
        tie_big = RemoteHostCandidate(
            host_id="z-tie-big-total",
            ssh_host="192.0.2.4",
            cpu_cores=64,
            ram_gib=case["tie_total_big"],
            available_ram_gib=case["tie_avail"],
            c11_accel_cached=True,
        )
        picked_tie, _ = select_cpu_offload_host((tie_small, tie_big))
        assert picked_tie is not None and picked_tie.host_id == tie_big.host_id

    for_all(
        _gen_case,
        _prop,
        examples=50,
        name="pbt_p1_8_low_avail_ram_excluded_and_total_tiebreak",
        shrink=_no_shrink,
    )


@pytest.mark.tier0
def test_pbt_p2_5_heavy_guard_flag_contract_and_honest_swap_commit_telemetry(tmp_path: Path) -> None:
    """PBT (P2-5): Guard never suggests unsupported flags + Windows/Linux commit-vs-swap telemetry invariants."""
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import patch

    from mindie_agent.core.platform import (
        PlatformKind,
        _read_linux_swapinfo,
        read_local_swap_usage,
    )
    from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
    from mindie_agent.offload.router import (
        LocalProbeSnapshot,
        OffloadRoutingError,
        _raise_heavy_local_workload_guard,
        route_workload,
    )

    counter = 0

    def _gen_case(rng: random.Random) -> dict[str, Any]:
        nonlocal counter
        counter += 1
        domain = rng.choice(("sim", "workflow"))
        if domain == "sim":
            cmd = rng.choice(("matrix", "sweep", "solve", "optimize", "screen"))
            default_exposed: tuple[str, ...] = ("--target", "--force-local")
        else:
            cmd = rng.choice(("model-ceiling", "model-advisor", "calibrate-stack", "profile-capture"))
            default_exposed = (
                ("--target", "--force-local", "--analytical-only", "--analytical-preview")
                if cmd in ("model-ceiling", "model-advisor")
                else ("--target", "--force-local")
            )
        custom_flags = tuple(
            rng.sample(
                ("--target", "--force-local", "--fast", "--analytical-only", "--json"),
                k=rng.randint(1, 5),
            )
        )
        phys_gib = rng.choice((8, 16, 32, 64))
        pf_extra_gib = rng.choice((0, 4, 8, 16, 32))
        commit_total = (phys_gib + pf_extra_gib) * (1024**3)
        commit_avail = rng.randint(0, commit_total)
        linux_swap_total_kb = rng.choice((0, 2 * 1024**2, 8 * 1024**2, 16 * 1024**2))
        linux_swap_free_kb = rng.randint(0, linux_swap_total_kb) if linux_swap_total_kb else 0
        return {
            "idx": counter,
            "domain": domain,
            "cmd": cmd,
            "default_exposed": default_exposed,
            "custom_flags": custom_flags,
            "phys_bytes": phys_gib * (1024**3),
            "commit_total": commit_total,
            "commit_avail": commit_avail,
            "linux_swap_total_kb": linux_swap_total_kb,
            "linux_swap_free_kb": linux_swap_free_kb,
        }

    def _prop(case: dict[str, Any]) -> None:
        small_local = LocalProbeSnapshot(8, 16.0, 10.0, True, True)
        policy = OffloadPolicy(
            tier=WorkloadTier.T2,
            command_domain=case["domain"],
            command_name=case["cmd"],
            work_units=16,
        )

        # (1) Default route_workload guard MUST ONLY suggest flags in default_exposed.
        with pytest.raises(OffloadRoutingError) as exc_def:
            route_workload(policy, local_probe=small_local, machines=())
        err_def = exc_def.value
        assert err_def.error_code == "HEAVY_LOCAL_WORKLOAD_GUARD"
        def_text = " ".join(
            [
                str(err_def),
                err_def.remediation or "",
                *(f"{h.expected} {h.suggestion} {h.example}" for h in err_def.input_repair),
            ]
        )
        for flag in ("--fast", "--analytical-only"):
            if flag not in case["default_exposed"]:
                assert flag not in def_text, f"{case['domain']} {case['cmd']} leaked unsupported {flag}"

        # (2) Explicit supported_flags contract MUST NEVER suggest an unexposed fast flag.
        with pytest.raises(OffloadRoutingError) as exc_custom:
            _raise_heavy_local_workload_guard(policy, small_local, supported_flags=case["custom_flags"])
        custom_text = " ".join(
            [
                str(exc_custom.value),
                exc_custom.value.remediation or "",
                *(f"{h.expected} {h.suggestion} {h.example}" for h in exc_custom.value.input_repair),
            ]
        )
        for flag in ("--fast", "--analytical-only"):
            if flag not in case["custom_flags"]:
                assert flag not in custom_text, f"Custom contract leaked unsupported {flag}: {custom_text}"

        # (3) Windows MEMORYSTATUSEX telemetry invariants (zero swap conflation, exact conservation).
        def _fake_win_mem(ref: object) -> int:
            obj = ref._obj  # type: ignore[attr-defined]
            obj.ullTotalPhys = case["phys_bytes"]
            obj.ullAvailPhys = case["phys_bytes"] // 2
            obj.ullTotalPageFile = case["commit_total"]
            obj.ullAvailPageFile = case["commit_avail"]
            return 1

        fake_windll = SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=_fake_win_mem))
        with patch.object(ctypes, "WinDLL", lambda *_a, **_kw: fake_windll.kernel32, create=True):
            win_usage = read_local_swap_usage(PlatformKind.WIN32)
        assert win_usage.metric_kind == "commit_charge"
        assert win_usage.total_bytes == 0
        assert win_usage.used_bytes == 0
        assert win_usage.free_bytes == 0
        assert win_usage.used_pct == 0.0
        assert win_usage.commit_total_bytes == case["commit_total"]
        assert win_usage.commit_used_bytes + win_usage.commit_free_bytes == win_usage.commit_total_bytes
        assert 0.0 <= win_usage.commit_used_pct <= 100.0
        assert win_usage.pagefile_total_bytes == max(0, case["commit_total"] - case["phys_bytes"])

        # (4) Linux /proc/meminfo swap conservation invariants.
        meminfo = tmp_path / f"meminfo_{case['idx']}"
        meminfo.write_text(
            f"SwapTotal: {case['linux_swap_total_kb']} kB\nSwapFree: {case['linux_swap_free_kb']} kB\n",
            encoding="utf-8",
        )
        tot, used, free = _read_linux_swapinfo(meminfo)
        assert tot == case["linux_swap_total_kb"] * 1024
        assert used + free == tot
        assert 0 <= used <= tot

    for_all(
        _gen_case,
        _prop,
        examples=40,
        name="pbt_p2_5_guard_flags_and_swap_commit_invariants",
        shrink=_no_shrink,
    )
