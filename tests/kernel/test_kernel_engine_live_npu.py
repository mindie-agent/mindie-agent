# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""One leased die. Cold MIX build, A/B/A graph capture, raw device tasks and teardown."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.contracts.kernel import MatchStatus
from mindie_agent.core.io import source_fingerprint
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.exp.api import ExperimentFingerprint
from mindie_agent.exp.ledger import EvidenceIntent, ExperimentLedger, bind_device_verifier
from mindie_agent.integrations.kernel_bridge import read_bundle, verify_bundle, verify_device_runs


@pytest.mark.live_npu
@pytest.mark.skipif(
    os.environ.get("MINDIE_LIVE_NPU") != "1", reason="Set MINDIE_LIVE_NPU=1 on an authorized Direct-ELF target",
)
@pytest.mark.case_timeout(89)
def test_direct_elf_mix_aba_replay_and_device_attribution(request: pytest.FixtureRequest, tmp_path: Path):
    from tests.conftest import record_live_npu_case_evidence

    visible = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    assert visible.isdecimal(), "one leased die must be visible"
    kit = Path(os.environ.get("MINDIE_LIVE_KERNEL_RUNTIME", "/workspace/megakernel_ws/shared_assets/runtime"))
    script = kit / "direct_elf_harness.py"
    assert script.is_file(), "install the clean-room target kit or set MINDIE_LIVE_KERNEL_RUNTIME"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    work = tmp_path / "aba"
    checkout = Path(__file__).resolve().parents[2]
    result = run_owned(ProcessSpec(
        (sys.executable, "-u", str(script), "aba", str(work)), Deadline.from_timeout(84), cwd=tmp_path,
        env_overrides=(("PYTHONPATH", os.pathsep.join((str(checkout), str(kit), os.environ.get("PYTHONPATH", "")))),
                       ("TMPDIR", str(scratch)), ("HOME", str(tmp_path)), ("ASCEND_LAUNCH_BLOCKING", "0")),
    ))
    assert result.outcome is OutcomeState.SUCCEEDED and result.exit_code == 0, (
        result.elapsed_ms, result.stderr[-4096:], result.stdout[-2048:],
    )
    assert result.elapsed_ms < 90_000 and not result.timed_out
    outcome = json.loads((work / "result.json").read_text())
    assert outcome["teardown"] and outcome["wrong_target_rejected"]
    assert outcome["prelaunch_rejections"] == ["digest", "ABI", "stream", "reload_while_live", "extent", "order"]
    assert [row["generation"] for row in outcome["async"]] == [1, 2, 3]
    for row in outcome["async"]:
        assert row["fixed_addresses"] == row["multistream_handoff"] == row["rebinding_negative"] == "pass"
        assert row["replay"] == {"repeatability": "pass", "eager_vs_graph": "pass",
                                 "expected_per_input": "pass", "count": 10}
    assert outcome["values"] == [22, 29, 22] and outcome["generation"] == [1, 2, 3]
    assert outcome["stale_rejections"] == ["stale_graph_gen"] * 2
    assert outcome["native_stale_rejections"] == outcome["stale_rejections"]
    assert outcome["negative"] == MatchStatus.STALE_GRAPH_GEN
    assert outcome["bridge_sha256"] == hashlib.sha256((work / "bridge.so").read_bytes()).hexdigest()
    images = list((work / "evidence").glob("*.elf"))
    assert len(images) == 2 and {p.stat().st_size for p in images} == {outcome["elf_bytes"]}
    a, b = outcome["device_sha256"]
    assert a != b and {hashlib.sha256(p.read_bytes()).hexdigest() for p in images} == {a, b}
    report = verify_bundle(work / "evidence")
    assert report.verified and len(report.matches) == outcome["matches"] == 36
    replays = [m for m in report.matches if m.key.graph_generation is not None]
    assert len(replays) == outcome["observed_replays"] == 30
    assert [m.device_sha256 for m in replays] == [a]*10 + [b]*10 + [a]*10
    assert len({m.observations[0].source_row_index for m in report.matches}) == 36
    assert {m.observations[0].device_id for m in report.matches} == {int(visible)}
    assert all(m.observations[0].core_type == "MIX" for m in report.matches)
    assert len({m.dispatches[0].module_generation for m in replays}) == 3
    # Store a structural probe only. No timing trials or service promotion can be inferred.
    identity = source_fingerprint(checkout, deadline=Deadline.from_timeout(3))
    assert identity.git_head and identity.dirty is not None
    ledger = ExperimentLedger(tmp_path / "probe.sqlite3")
    ledger.init_campaign("mix")
    source = hashlib.sha256((kit / "probe_mix.asc").read_bytes()).hexdigest()
    fingerprint = ExperimentFingerprint("sha256:" + source, identity.git_head, identity.dirty, "mix-aba")
    with bind_device_verifier(verify_device_runs):
        ledger.record_experiment(
            "mix", exp_id="probe", hypothesis="disambiguate the loaded device image on every replay",
            fingerprint=fingerprint, run_ids=(replays[0].key.worker.run,), require_device_elf=True,
            compile_ok=True, evidence=tuple(EvidenceIntent(a.ref) for a in read_bundle(work / "evidence")),
        )
        verified = ExperimentLedger(ledger.db_path).verify_experiment("mix", "probe")
    assert verified.device_elf_verified and verified.device == report
    assert not verified.verified and "no_verified_measurement_artifact" in verified.problems
    record_live_npu_case_evidence(
        request,
        execution_mode="graph",
        backend="direct_elf",
        graph_captured=True,
        cli_invoked=False,
    )
    print(f"cold A/B/A {outcome['elapsed_s']:.2f}s, {outcome['elf_bytes']} B each, 36 tasks, 30 replays")
