# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""A single host library and equal size images cannot identify a device launch."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.kernel import KERNEL_CODEC, BuildMode, BuildPurpose, MatchStatus
from mindie_agent.integrations.kernel_bridge import read_bundle, verify_bundle, verify_device_runs
from mindie_agent.kernel.attribution import read_tasks

from .records import SOURCE, artifact, digest, elf, run


def test_aba_all_replays_keep_occurrences_and_loaded_bytes(tmp_path: Path):
    case = run()
    assert len(elf()) == len(elf(18)) and digest(elf()) != digest(elf(18))
    result = verify_bundle(case.write(tmp_path))
    assert result.verified and result.loads_verified and not result.problems
    assert [r.device_sha256 for r in result.matches] == [digest(elf(k)) for k in (11, 11, 18, 18, 11, 11)]
    assert [r.observations[0].source_row_index for r in result.matches] == list(range(2, 8))
    for invocation, row in zip(case.plan.expected, result.matches, strict=True):
        assert row.build_key == invocation.build_key
        assert row.observations[0].duration_ns == 1125
        assert row.observations[0].start_ns == row.dispatches[0].start_ns + 23
        assert row.dispatches[0].key == invocation.key


@pytest.mark.parametrize("mode", [
    "missing", "stale", "duplicate", "excess", "ambiguous", "bytes", "out-of-lifetime", "wrong-worker",
    "wrong-ordinal", "wrong-rank", "wrong-phase", "wrong-replica", "missing-capture", "duplicate-capture",
])
def test_same_name_launch_misattribution(tmp_path: Path, mode: str):
    case = run()
    windows = list(case.log.windows)
    captures = list(case.log.captures)
    base = windows[2]
    key = base.key
    status = MatchStatus.MISSING
    if mode == "missing":
        del windows[2]
    elif mode == "stale":
        windows[2] = replace(base, key=replace(key, graph_generation=1))
        status = MatchStatus.STALE_GRAPH_GEN
    elif mode == "duplicate":
        windows.append(base)
        status = MatchStatus.DUPLICATE
    elif mode == "excess":
        windows.append(replace(base, key=replace(key, step=77)))
    elif mode == "ambiguous":
        windows.append(replace(base, function_generation=1, module_generation=1))
        status = MatchStatus.AMBIGUOUS
    elif mode == "bytes":
        windows[2] = replace(base, function_generation=1, module_generation=1)
        status = MatchStatus.WRONG_ARTIFACT
    elif mode == "out-of-lifetime":
        loads = list(case.loads.loads)
        loads[1] = replace(loads[1], loaded_ns=base.start_ns + 1)
        case = replace(case, loads=replace(case.loads, loads=tuple(loads)))
        status = MatchStatus.WRONG_ARTIFACT
    elif mode == "missing-capture":
        del captures[1]
        status = MatchStatus.STALE_GRAPH_GEN
    elif mode == "duplicate-capture":
        captures.append(captures[1])
        status = MatchStatus.AMBIGUOUS
    else:
        keys = {
            "wrong-worker": replace(key, worker=replace(key.worker, worker_incarnation="next")),
            "wrong-replica": replace(key, worker=replace(key.worker, replica="second")),
            "wrong-rank": replace(key, worker=replace(key.worker, rank=1)),
            "wrong-ordinal": replace(key, entry_ordinal=1),
            "wrong-phase": replace(key, phase="draft"),
        }
        windows[2] = replace(base, key=keys[mode])
    case = replace(case, log=replace(case.log, windows=tuple(windows), captures=tuple(captures)))
    outcome = verify_bundle(case.write(tmp_path))
    assert not outcome.verified and len(outcome.matches) == 6
    assert outcome.matches[2].status is status
    if mode == "excess":
        assert any(p.startswith("excess:dispatch") for p in outcome.problems)


@pytest.mark.parametrize("mode", ["duplicate", "missing", "excess", "model", "unknown", "stream", "wrong-core"])
def test_raw_trace_counterexamples_keep_full_denominator(tmp_path: Path, mode: str):
    case = run()
    lines = case.csv.splitlines()
    expected = MatchStatus.MISSING
    if mode == "duplicate":
        lines.append(lines[1])
        expected = MatchStatus.DUPLICATE
    if mode == "excess":
        lines.append(lines[1].replace(b"11.023", b"999.023"))
        expected = MatchStatus.MATCHED
    if mode == "missing":
        del lines[1]
    if mode == "model":
        lines[1] = lines[1].replace(b",21", b",22")
        expected = MatchStatus.STALE_GRAPH_GEN
    if mode == "stream":
        lines[1] = lines[1].replace(b",7,3,", b",7,6,")
    if mode == "unknown":
        lines[1] = lines[1].replace(b"probe", b"unrelated")
        expected = MatchStatus.AMBIGUOUS
    if mode == "wrong-core":
        lines[1] = lines[1].replace(b"MIX_AIC", b"AI_CORE")
        expected = MatchStatus.AMBIGUOUS
    raw = b"\n".join(lines)
    log = replace(case.log, traces=(replace(case.log.traces[0], sha256=digest(raw)),))
    outcome = verify_bundle(replace(case, csv=raw, log=log).write(tmp_path))
    assert not outcome.verified and len(outcome.matches) == 6 and outcome.matches[0].status is expected
    if mode == "duplicate":
        assert len(outcome.matches[0].observations) == 2
    if mode == "excess":
        assert any(p.startswith("excess:task_row") for p in outcome.problems)


def test_ambiguous_module_and_wrong_abi_fail_load_chain(tmp_path: Path):
    case = run()
    a, b, last = case.loads.loads
    reused = replace(last, module_generation=a.module_generation)
    with pytest.raises(ValueError, match="module generation"):
        verify_bundle(replace(case, loads=replace(case.loads, loads=(a, b, reused))).write(tmp_path))
    for bad in (
        replace(b, module_generation=a.module_generation), replace(b, function_generation=a.function_generation),
        replace(b, loaded_ns=a.unloaded_ns - 1),
        replace(b, load_rc=1), replace(b, lookup_rc=1), replace(b, abi_sha256=SOURCE),
        replace(b, device_sha256=a.device_sha256), replace(b, entry="unknown"),
    ):
        changed = replace(case, loads=replace(case.loads, loads=(a, bad, last)))
        with pytest.raises(ValueError):
            verify_bundle(changed.write(tmp_path))
    bad_build = replace(artifact(), mode=BuildMode.SANITIZER, purpose=BuildPurpose.SANITIZER)
    with pytest.raises(ValueError, match="instrumented"):
        verify_bundle(replace(case, manifest=replace(case.manifest, artifacts=(bad_build, artifact(18)))).write(tmp_path))
    case.write(tmp_path)
    (tmp_path / "11.elf").write_bytes(elf(18))
    with pytest.raises(ValueError, match="device_elf"):
        verify_bundle(tmp_path)


@pytest.mark.parametrize(("repeats", "swap"), [(1, ""), (2, ""), (2, "dispatch"), (2, "capture"), (2, "both")])
def test_every_replay_requires_all_repeated_function_tasks(tmp_path: Path, repeats: int, swap: str):
    case = run()
    extra = replace(case.log.captures[0], sequence=1, task_id=8)
    expected = list(case.plan.expected)
    windows = list(case.log.windows)
    lines = case.csv.splitlines()
    for i in range(repeats):
        key = replace(expected[i].key, entry_ordinal=1)
        expected.append(replace(expected[i], key=key))
        windows.append(replace(windows[i], key=key, task_id=8))
        lines[i+1] = lines[i+1].replace(b"1.125", b"0.375")
        lines.append(lines[i+1].replace(b",7,3,", b",8,3,").replace(b".023,", b".525,"))
    raw = b"\n".join(lines)
    captures = [*case.log.captures, extra]
    if swap in ("dispatch", "both"):
        # Both calls use the very same native function. Only their task IDs differ.
        for i in range(repeats):
            windows[i] = replace(windows[i], task_id=8)
            windows[6+i] = replace(windows[6+i], task_id=7)
    if swap in ("capture", "both"):
        captures[0] = replace(captures[0], sequence=1)
        captures[-1] = replace(captures[-1], sequence=0)
    log = replace(case.log, windows=tuple(windows), captures=tuple(captures),
                  traces=(replace(case.log.traces[0], sha256=digest(raw)),))
    changed = replace(case, csv=raw, log=log, plan=replace(case.plan, expected=tuple(expected)))
    outcome = verify_bundle(changed.write(tmp_path))
    assert outcome.verified == (repeats == 2 and not swap)
    if swap:
        assert [m.status for m in outcome.matches].count(MatchStatus.AMBIGUOUS) == 4
    else:
        assert all(m.status is MatchStatus.MATCHED for m in outcome.matches)
    if repeats == 1:
        assert any(p.startswith("incomplete_replay:") for p in outcome.problems)


def test_extra_pack_straddling_the_replay_start_is_excess(tmp_path: Path):
    case = run()
    raw = case.csv + b"1,11,3,pack,AI_CORE,10.975,0.100,21\n"
    log = replace(case.log, traces=(replace(case.log.traces[0], sha256=digest(raw)),))
    verdict = verify_bundle(replace(case, csv=raw, log=log).write(tmp_path))
    assert not verdict.verified and any(p.endswith(":pack") for p in verdict.problems)


def test_identical_bytes_cannot_select_between_two_build_keys(tmp_path: Path):
    case = run()
    a, b = case.manifest.artifacts
    alternate = replace(a, build_key=digest(b"other flags"))
    expected = tuple(
        replace(e, build_key=alternate.build_key) if e.key.graph_generation == 3 else e
        for e in case.plan.expected
    )
    case = replace(case, plan=replace(case.plan, expected=expected),
                   manifest=replace(case.manifest, artifacts=(a, b, alternate)))
    with pytest.raises(ValueError, match="ambiguous build keys"):
        verify_bundle(case.write(tmp_path))


def test_tp1_replicas_need_independent_loads_and_all_launches(tmp_path: Path):
    a, b = run(), run(replica="replica-b", tick=100_000)
    assert a.loads.loads[0].worker.rank == b.loads.loads[0].worker.rank == 0
    log = replace(a.log, windows=a.log.windows + b.log.windows, captures=a.log.captures + b.log.captures,
                  traces=a.log.traces + b.log.traces)
    case = replace(a, plan=replace(a.plan, expected=a.plan.expected + b.plan.expected),
                   loads=replace(a.loads, loads=a.loads.loads + b.loads.loads), log=log)
    case.write(tmp_path)
    (tmp_path / "replica-b.csv").write_bytes(b.csv)
    result = verify_bundle(tmp_path)
    assert result.verified and len(result.matches) == 12
    with pytest.raises(ValueError, match="missing expected worker"):
        verify_bundle(replace(case, loads=a.loads).write(tmp_path))
    lost = replace(log, windows=log.windows[:-1])
    incomplete = verify_bundle(replace(case, log=lost).write(tmp_path))
    assert not incomplete.verified and incomplete.matches[-1].status is MatchStatus.MISSING
    assert incomplete.matches[-1].key.worker.replica == "replica-b"


def test_checks_identity_bytes_and_exact_wire_fields(tmp_path: Path):
    case = run()
    refs = read_bundle(case.write(tmp_path))
    repeated = read_bundle(run("other").write(tmp_path / "other"))
    with pytest.raises(ValueError, match="trace reused"):
        verify_device_runs((*refs, *repeated), frozenset({"candidate", "other"}), SOURCE)
    for items, runs, source in (
        (refs, {"other"}, SOURCE), (refs, {"candidate", "extra"}, SOURCE), (refs, {"candidate"}, "1"*64),
        (refs[:-1], {"candidate"}, SOURCE), (refs + refs[:1], {"candidate"}, SOURCE),
        ((replace(refs[0], content=b"{}"), *refs[1:]), {"candidate"}, SOURCE),
    ):
        with pytest.raises(ValueError):
            verify_device_runs(items, frozenset(runs), source)
    doc = json.loads(KERNEL_CODEC.dumps(case.loads))
    doc["loads"][0] = {"loaded": True, "filename": "probe.elf"}
    (tmp_path / "loads.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        verify_bundle(tmp_path)
    with pytest.raises(ValueError):
        replace(case.plan, expected=case.plan.expected*2)
    for data in (b"invalid\n", case.csv.replace(b"11.023", b"NaN"), case.csv.replace(b"Task ID", b"Model ID")):
        with pytest.raises(ValueError):
            read_tasks(data, digest(data))
