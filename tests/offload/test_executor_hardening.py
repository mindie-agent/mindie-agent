# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/Tier-1 hardening tests for offload/executor.py (Codex task-3653 P1-6, P1-7, P2-4)."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import shlex
import shutil
import stat
import sys
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from mindie_agent.coord.api import MachineRecord
from mindie_agent.coord.machines import upsert_machine
from mindie_agent.core.api import (
    Deadline,
    ExitCode,
    OutcomeState,
    ProcessSpec,
    run_owned,
)
from mindie_agent.core.io import sha256_file
from mindie_agent.offload import executor as ex
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.router import RemoteHostCandidate, route_workload
from mindie_agent.remote.api import JobAction, JobLifecycleState, RemoteJobRequest
from mindie_agent.remote.artifact_stream import ArtifactPushResult
from mindie_agent.remote.cli import _build_parser as build_remote_parser
from mindie_agent.remote.ops_exec import remote_job
from mindie_agent.remote.target import get_job_state, machines_json_path


def _make_unified_source_tree(root: Path, *, marker: str = "v1") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "mindie-agent"\nversion = "0.2.0"\n'
        'dependencies = ["PyYAML>=6.0,<7", "packaging>=24.0"]\n',
        encoding="utf-8",
    )
    files = {
        "mindie_agent/__init__.py": f"MARKER = {marker!r}\n",
        "mindie_agent/__main__.py": "def main():\n    return 0\n",
        "mindie_agent/core/__init__.py": "CORE = True\n",
        "mindie_agent/workflows/__init__.py": "",
        "mindie_agent/workflows/calibrate_stack.py": (
            f"import yaml, packaging\nMARKER = {marker!r}\n"
            "def main():\n    return 0\n"
        ),
        "mindie_agent/profiler/__init__.py": f"MARKER = {marker!r}\n",
        "mindie_agent/profiler/__main__.py": "def main():\n    return 0\n",
        "mindie_agent/profiler/observed_contracts/__init__.py": "X = 1\n",
        "mindie_agent/profiler/bench/__init__.py": "X = 1\n",
        "mindie_agent/profiler/bench/operators.py": "X = 1\n",
        "mindie_agent/profiler/bench/observations.py": "X = 1\n",
        "mindie_agent/profiler/memory/__init__.py": "X = 1\n",
        "mindie_agent/profiler/memory/memory_profile.py": "X = 1\n",
        "mindie_agent/profiler/abi/__init__.py": "X = 1\n",
        "mindie_agent/profiler/abi/op_api_registry.py": "X = 1\n",
        "mindie_agent/sim/__init__.py": f"MARKER = {marker!r}\n",
        "mindie_agent/sim/__main__.py": "def main():\n    return 0\n",
        "mindie_agent/sim/api.py": "X = 1\n",
        "mindie_agent/sim/runtime_advisor.py": "X = 1\n",
    }
    for rel, content in files.items():
        fpath = root / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
    return root


@dataclass
class LocalStaging:
    home: Path
    commands: list[str] = field(default_factory=list)
    uploads: list[Path] = field(default_factory=list)

    def create_python(self, name: str, *, with_pip: bool) -> Path:
        env = self.home / name
        flags = () if with_pip else ("--without-pip",)
        result = run_owned(ProcessSpec(
            (sys.executable, "-m", "venv", *flags, str(env)),
            deadline=Deadline.from_timeout(20.0),
        ))
        assert result.exit_code == 0, result.stderr.decode()
        return env / "bin" / "python3"

    def run(self, host: str, command: str, cwd: str | None, timeout_s: float) -> ex.RemoteExecResult:
        self.commands.append(command)
        result = run_owned(ProcessSpec(
            ("/bin/sh", "-c", command),
            deadline=Deadline.from_timeout(timeout_s),
            cwd=Path(cwd) if cwd is not None else self.home,
            env_overrides=(("HOME", str(self.home)), ("PYTHONPATH", "")),
        ))
        exit_code = result.exit_code if result.exit_code is not None else 1
        return ex.RemoteExecResult(
            result.outcome is OutcomeState.SUCCEEDED, exit_code,
            result.stdout.decode(), result.stderr.decode(),
        )

    def push(self, host: str, local_path: Path, remote_path: str) -> ArtifactPushResult:
        destination = Path(remote_path)
        assert destination.is_absolute() and destination.is_relative_to(self.home)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, destination)
        self.uploads.append(destination)
        digest = sha256_file(destination)
        assert digest == sha256_file(local_path)
        return ArtifactPushResult(local_path.name, remote_path, destination.stat().st_size, digest)


@pytest.fixture
def local_staging(tmp_path: Path) -> LocalStaging:
    if os.name != "posix":
        pytest.skip("Requires POSIX package staging commands")
    home = tmp_path / "remote-home"
    home.mkdir()
    return LocalStaging(home)


# ---------------------------------------------------------------------------
# P2-4: Space-containing interpreter paths preserved in real POSIX /bin/sh
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Requires /bin/sh")
def test_p2_4_real_posix_sh_discovery_preserves_space_containing_python_path(tmp_path: Path) -> None:
    """Real `/bin/sh` execution of discovery script preserves interpreter paths containing spaces."""
    spaced_dir = tmp_path / "my python envs" / "Ascend 3.12 runtime" / "bin"
    spaced_dir.mkdir(parents=True)
    spaced_py = spaced_dir / "python3"
    spaced_py.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n",
        encoding="utf-8",
        newline="\n",
    )
    spaced_py.chmod(spaced_py.stat().st_mode | stat.S_IXUSR)

    def _real_sh_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> ex.RemoteExecResult:
        outcome = run_owned(
            ProcessSpec(
                argv=("/bin/sh", "-c", cmd),
                deadline=Deadline.from_timeout(15.0),
                env_overrides=(("HOME", str(tmp_path / "home with spaces")),),
            )
        )
        return ex.RemoteExecResult(
            ok=(outcome.exit_code == 0),
            exit_code=outcome.exit_code if outcome.exit_code is not None else 1,
            stdout=outcome.stdout.decode("utf-8", errors="replace"),
            stderr=outcome.stderr.decode("utf-8", errors="replace"),
        )

    probe = ex.discover_remote_python(
        "ascend-space-live",
        requested_python=str(spaced_py),
        remote_runner=_real_sh_runner,
    )
    assert probe.meets_min_version is True
    assert probe.python_bin == str(spaced_py)
    assert probe.version is not None

    # Verify argv rewrite + shell execution also preserves spaces verbatim.
    argv = ex._apply_remote_python_to_argv(
        ("python3", "-c", "import sys; print('OK_SPACED')"),
        probe.python_bin,
    )
    assert argv[0] == str(spaced_py)
    shell_cmd = " ".join(shlex.quote(tok) for tok in argv)
    run_res = _real_sh_runner("ascend-space-live", shell_cmd, None, 10.0)
    assert run_res.ok and "OK_SPACED" in run_res.stdout


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Requires /bin/sh")
def test_p2_4_real_posix_sh_home_glob_with_spaces(tmp_path: Path) -> None:
    """Select a concrete interpreter matched by a wildcard under a space-containing HOME."""
    spaced_home = tmp_path / "home with spaces"
    venv_bin = spaced_home / ".local" / "share" / "uv" / "python" / "cpython-3.199-test" / "bin"
    venv_bin.mkdir(parents=True)
    venv_py = venv_bin / "python3"
    venv_py.write_text(
        "#!/bin/sh\nprintf '3.199.0\\n'\n",
        encoding="utf-8",
        newline="\n",
    )
    venv_py.chmod(venv_py.stat().st_mode | stat.S_IXUSR)

    empty_path_dir = tmp_path / "empty_bin"
    empty_path_dir.mkdir()
    cmd = ex._build_remote_python_discovery_cmd(min_version=(3, 199))
    outcome = run_owned(
        ProcessSpec(
            argv=("/bin/sh", "-c", cmd),
            deadline=Deadline.from_timeout(15.0),
            env_overrides=(
                ("HOME", str(spaced_home)),
                ("PATH", str(empty_path_dir)),
            ),
        )
    )
    assert outcome.exit_code == 0, outcome.stderr.decode("utf-8", errors="replace")
    assert outcome.stdout.decode().splitlines() == [f"MINDIE_PY_PROBE|FOUND|{venv_py}|3.199.0"]
    assert outcome.stderr == b""


# ---------------------------------------------------------------------------
# P1-7: Background promotion waits under original deadline & preserves job_id
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_p1_7_background_promotion_recovers_output_when_completed_within_deadline(
    tmp_path: Path, loopback_ssh: Path,
) -> None:
    upsert_machine(MachineRecord(alias="build", ssh_host="build.example", ssh_user="tester"), path=machines_json_path())
    code = (
        "import sys, time; "
        "print('head', flush=True); "
        "time.sleep(1.25); "
        "print('o' * 350_000 + 'stdout-tail'); "
        "print('e' * 90_000 + 'stderr-tail', file=sys.stderr)"
    )
    command = shlex.join([sys.executable, "-c", code])
    receipt = ex._default_remote_runner("build", command, str(tmp_path), 5.0)
    assert receipt.ok and receipt.exit_code == 0 and receipt.status == "completed"
    assert receipt.target_key == "build:22:tester:host"
    assert receipt.stdout == "head\n" + "o" * 350_000 + "stdout-tail\n"
    assert receipt.stderr == "e" * 90_000 + "stderr-tail\n"
    assert receipt.job_id is not None
    state = remote_job(RemoteJobRequest(JobAction.STATUS, target="build", job_id=receipt.job_id))
    assert not state.is_error and state.payload is not None and state.payload["state"] == JobLifecycleState.COMPLETED
    saved = get_job_state(receipt.job_id)
    assert saved is not None and saved.state is JobLifecycleState.COMPLETED


@pytest.mark.tier1
def test_p1_7_background_still_running_at_deadline_returns_unknown_offload_receipt(
    tmp_path: Path, loopback_ssh: Path,
) -> None:
    upsert_machine(MachineRecord(alias="build", ssh_host="build.example", ssh_user="tester"), path=machines_json_path())
    policy = OffloadPolicy(
        tier=WorkloadTier.T2, command_domain="profiler", command_name="analyze",
        target="build", work_units=16, outer_timeout_s=2.0, requires_zero_raw_pull=True,
    )
    decision = route_workload(
        policy, machines=(RemoteHostCandidate("build", "build.example", cpu_cores=64, ram_gib=256.0, available_ram_gib=256.0),),
    )
    receipt = ex.execute_offloaded(
        policy, decision,
        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(20)"],
        cwd=tmp_path, auto_sync_package=False,
    )

    assert receipt.outcome is OutcomeState.UNKNOWN
    assert receipt.exit_code == int(ExitCode.UNCERTAIN)
    assert receipt.error_code == "REMOTE_EXEC_BACKGROUNDED"
    job_id = receipt.remote_job_id
    assert job_id is not None and job_id.startswith("job_")
    saved = get_job_state(job_id)
    assert saved is not None and saved.target_key == "build:22:tester:host"
    assert receipt.error_message is not None
    assert "status=unknown" in receipt.error_message
    assert f"mindie remote job status --job-id {job_id} --target build" in receipt.error_message
    stopped = remote_job(RemoteJobRequest(JobAction.STOP, target="build", job_id=job_id, grace_ms=100))
    assert not stopped.is_error and stopped.payload is not None and stopped.payload["state"] == "killed"


@pytest.mark.tier1
def test_cold_probe_returns_false_for_dotted_entry_point_and_dependency(tmp_path: Path) -> None:
    def cold_runner(_target, command, _cwd, timeout):
        python, *args = shlex.split(command)
        process = run_owned(ProcessSpec((python, "-S", *args), Deadline.from_timeout(timeout), cwd=tmp_path))
        assert process.exit_code == 0, process.stderr
        return ex.RemoteExecResult(True, 0, process.stdout.decode(), process.stderr.decode())

    entry = "mindie_agent.sim.cli.ceiling"
    probe = ex._probe_remote_package(
        "cold", "mindie-agent", sys.executable, cold_runner, entry_point=entry,
        runtime_dependencies=("mindie_agent.workflow_dependency",),
    )
    assert probe["has_module"] is False
    assert probe["has_entry_point"] is False
    assert probe["missing_runtime_deps"] == ["mindie_agent.workflow_dependency"]


@pytest.mark.tier0
def test_remote_timeout_remediation_parses_with_job_id() -> None:
    target, job_id = "host with spaces", "job's id"
    argv = shlex.split(ex._build_reconcile_command(target, job_id))
    assert argv[:2] == ["mindie", "remote"]
    parsed = build_remote_parser().parse_args(argv[2:])
    assert (parsed.action, parsed.job_id, parsed.target) == ("status", job_id, target)


# ---------------------------------------------------------------------------
# P1-6: Canonical unified wheel + exact digest + isolated venv + entry-point smoke
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_p1_6_canonical_wheel_carries_requires_dist_and_build_digest(tmp_path: Path) -> None:
    """build_pure_python_wheel embeds declared pyproject.toml deps and MINDIE_BUILD_DIGEST."""
    repo = _make_unified_source_tree(tmp_path / "repo")
    digest = ex._compute_local_package_tree_digest("mindie-agent", source_root=repo)
    canonical_dist, roots = ex._discover_unified_package_roots("mindie-sim", repo)
    assert canonical_dist == "mindie-agent"
    assert set(roots.keys()) == {"mindie_agent"}

    primary_dir = roots["mindie_agent"]
    extra_roots = {k: v for k, v in roots.items() if k != "mindie_agent"}
    whl_path, whl_sha = ex.build_pure_python_wheel(
        canonical_dist,
        "0.2.0",
        primary_dir,
        tmp_path / "out",
        build_digest=digest,
        extra_package_roots=extra_roots,
    )
    assert len(whl_sha) == 64
    with zipfile.ZipFile(whl_path, "r") as zf:
        names = set(zf.namelist())
        assert all(entry.date_time == zipfile.ZipInfo().date_time for entry in zf.infolist())
        assert "mindie_agent/workflows/calibrate_stack.py" in names
        assert "mindie_agent/sim/__main__.py" in names
        assert "mindie_agent/profiler/__main__.py" in names
        metadata = zf.read("mindie_agent-0.2.0.dist-info/METADATA").decode("utf-8")
        assert "Requires-Dist: PyYAML>=6.0,<7" in metadata
        assert "Requires-Dist: packaging>=24.0" in metadata
        record = "mindie_agent-0.2.0.dist-info/RECORD"
        rows = {
            name: (checksum, size)
            for name, checksum, size in csv.reader(zf.read(record).decode("utf-8").splitlines())
        }
        assert rows.pop(record) == ("", "")
        for member, recorded_member in zip(sorted(names - {record}), sorted(rows), strict=True):
            assert member == recorded_member
            checksum, size = rows[member]
            contents = zf.read(member)
            assert checksum.startswith("sha256=")
            assert base64.urlsafe_b64decode(checksum.removeprefix("sha256=") + "=") == hashlib.sha256(contents).digest()
            assert int(size) == len(contents)
        stored_digest = zf.read("mindie_agent-0.2.0.dist-info/MINDIE_BUILD_DIGEST").decode("utf-8").strip()
        assert stored_digest == digest


@pytest.mark.skipif(os.name != "posix", reason="POSIX staging shell")
@pytest.mark.parametrize("has_venv", [True, False])
def test_concurrent_cold_installs_share_one_complete_environment(tmp_path: Path, has_venv: bool) -> None:
    repo = _make_unified_source_tree(tmp_path / "repo")
    digest = ex._compute_local_package_tree_digest("mindie-agent", source_root=repo)
    wheel, sha = ex.build_pure_python_wheel(
        "mindie-agent", "0.2.0", repo / "mindie_agent", tmp_path / "out", build_digest=digest,
    )
    directory = tmp_path / "worker environments" / digest[:16]
    script, python, site = ex._build_remote_venv_install_cmd(
        base_python=sys.executable, remote_venv_dir=str(directory), staged_wheels=((str(wheel), sha),),
        stage_digest=digest, has_venv=has_venv,
    )

    def install(_: int) -> str:
        result = run_owned(ProcessSpec(argv=("/bin/sh", "-c", script), deadline=Deadline.from_timeout(45.0)))
        assert result.exit_code == 0, result.stderr
        return result.stdout.decode()

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(install, range(2)))
    assert all(out.strip().endswith(site or python) for out in outputs)
    stamp = (Path(site) if site else directory) / ".mindie-build-digest"
    assert stamp.read_text().strip() == digest
    assert sum("Successfully installed" in out for out in outputs) == 1
    assert list(directory.glob("**/mindie_agent/workflows/calibrate_stack.py"))


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="POSIX staging shell")
def test_p1_6_stale_020_rejected_and_real_isolated_venv_end_to_end(tmp_path: Path) -> None:
    """Real Tier-1 execution: stages unified wheel into isolated digest-addressed venv with --no-deps --no-index
    and verifies exact digest, PyYAML+packaging, and requested worker entry point via `venv/bin/python -I`.
    """
    repo = _make_unified_source_tree(tmp_path / "repo", marker="fresh-build-2026")
    fake_remote_home = tmp_path / "remote_home"
    fake_remote_home.mkdir()
    stage_cache = tmp_path / "local_stage_cache"
    staging_bin = tmp_path / "staging-bin"
    staging_bin.mkdir()
    for tool in ("dirname", "mkdir", "rm"):
        executable = shutil.which(tool)
        assert executable is not None, f"Missing POSIX staging utility {tool}"
        (staging_bin / tool).symlink_to(executable)

    base_venv = tmp_path / "base-venv"
    setup = run_owned(ProcessSpec(
        argv=(sys.executable, "-m", "venv", str(base_venv)),
        deadline=Deadline.from_timeout(20.0),
    ))
    assert setup.exit_code == 0, setup.stderr.decode("utf-8", errors="replace")
    base_python = str(base_venv / "bin" / "python")
    site_probe = run_owned(ProcessSpec(
        argv=(base_python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"),
        deadline=Deadline.from_timeout(5.0),
    ))
    assert site_probe.exit_code == 0, site_probe.stderr.decode("utf-8", errors="replace")
    base_site = Path(site_probe.stdout.decode().strip())
    assert base_site.is_relative_to(base_venv)
    import packaging
    import yaml

    dep_sites = set()
    for module in (yaml, packaging):
        assert module.__file__ is not None
        dep_sites.add(str(Path(module.__file__).resolve().parent.parent))
    (base_site / "test-runtime-deps.pth").write_text("\n".join(sorted(dep_sites)) + "\n", encoding="utf-8")

    # Install the stale identity in the isolated base interpreter, with no matching build digest.
    stale_dist = base_site / "mindie_agent-0.2.0.dist-info"
    stale_dist.mkdir()
    (stale_dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: mindie-agent\nVersion: 0.2.0\n",
        encoding="utf-8",
    )
    stale_package = base_site / "mindie_agent"
    stale_package.mkdir()
    (stale_package / "__init__.py").write_text("MARKER = 'stale-build'\n", encoding="utf-8")

    pushed: list[str] = []

    def _local_push(_host: str, local_path: Path, remote_path: str) -> ArtifactPushResult:
        dst = Path(remote_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dst)
        pushed.append(remote_path)
        return ArtifactPushResult(local_path.name, remote_path, local_path.stat().st_size, hashlib.sha256(local_path.read_bytes()).hexdigest(), False, "rpc_bin")

    def _local_sh_runner(_host: str, cmd: str, cwd: str | None, timeout_s: float) -> ex.RemoteExecResult:
        outcome = run_owned(
            ProcessSpec(
                argv=("/bin/sh", "-c", cmd),
                deadline=Deadline.from_timeout(timeout_s),
                env_overrides=(("HOME", str(fake_remote_home)), ("PATH", str(staging_bin))),
            )
        )
        return ex.RemoteExecResult(
            ok=(outcome.exit_code == 0),
            exit_code=outcome.exit_code if outcome.exit_code is not None else 1,
            stdout=outcome.stdout.decode("utf-8", errors="replace"),
            stderr=outcome.stderr.decode("utf-8", errors="replace"),
        )

    stale = _local_sh_runner(
        "build.example",
        shlex.join([base_python, "-I", "-c", "import importlib.metadata as m, mindie_agent; "
                    "print(m.version('mindie-agent'), mindie_agent.MARKER)"]),
        None, 5.0,
    )
    assert stale.ok and stale.stdout.strip() == "0.2.0 stale-build"

    tampered = tmp_path / "tampered.whl"
    tampered.write_bytes(b"tampered wheel")
    reject_dir = fake_remote_home / "rejected"
    reject_dir.mkdir()
    previous_install = reject_dir / "existing-install"
    previous_install.write_bytes(b"preserve this installation")
    install, _, _ = ex._build_remote_venv_install_cmd(
        base_python=base_python, remote_venv_dir=str(reject_dir), staged_wheels=((str(tampered), "0" * 64),),
        stage_digest="0" * 64, has_venv=True,
    )
    rejected = _local_sh_runner("build.example", install, None, 5.0)
    assert rejected.exit_code == 1, rejected.stderr
    assert rejected.stdout == rejected.stderr == ""
    assert previous_install.read_bytes() == b"preserve this installation"

    expected_digest = ex._compute_local_package_tree_digest("mindie-agent", source_root=repo)

    # First sync: stale 0.2.0 MUST be rejected -> builds unified wheel -> creates isolated digest-addressed venv -> smokes entry point!
    r1, from_cache_1, dig_1 = ex._sync_remote_package_cached(
        "mindie-agent",
        target_host="asc-real-venv",
        python_bin=base_python,
        discover_python=False,
        source_root=repo,
        stage_cache_dir=stage_cache,
        remote_runner=_local_sh_runner,
        push_file_fn=_local_push,
        entry_point="mindie_agent.workflows.calibrate_stack",
    )
    assert from_cache_1 is False
    assert dig_1 == expected_digest
    assert r1.mode == "wheel_installed"
    assert r1.import_smoke_passed is True
    assert r1.remote_python_bin is not None
    assert f"/venvs/{expected_digest[:16]}/bin/python" in r1.remote_python_bin
    assert Path(r1.remote_python_bin).is_file()
    assert pushed
    assert all(Path(path).is_absolute() and Path(path).is_relative_to(fake_remote_home) for path in pushed)

    # Verify the staged venv actually runs the worker entry point with the FRESH marker!
    verify_proc = run_owned(
        ProcessSpec(
            argv=(
                r1.remote_python_bin,
                "-I",
                "-c",
                "import mindie_agent.workflows.calibrate_stack as cs; print(cs.MARKER)",
            ),
            deadline=Deadline.from_timeout(10.0),
        )
    )
    assert verify_proc.exit_code == 0, verify_proc.stderr.decode("utf-8", errors="replace")
    assert verify_proc.stdout.decode("utf-8").strip() == "fresh-build-2026"

    # Second sync with bypass_cache=True (remote host ALREADY has exact-digest venv):
    # MUST certify as already_compatible with 0 new uploads!
    pushes_before = len(pushed)
    r2, from_cache_2, _ = ex._sync_remote_package_cached(
        "mindie-agent",
        target_host="asc-real-venv",
        python_bin=base_python,
        discover_python=False,
        source_root=repo,
        stage_cache_dir=stage_cache,
        remote_runner=_local_sh_runner,
        push_file_fn=_local_push,
        bypass_cache=True,
        entry_point="mindie_agent.workflows.calibrate_stack",
    )
    assert from_cache_2 is False
    assert r2.mode == "already_compatible"
    assert r2.remote_python_bin == r1.remote_python_bin
    assert len(pushed) == pushes_before

    # An incomplete receipt has the genuine digest and key but lacks runtime identity.
    cache_file, = stage_cache.glob("*.json")
    valid_cache = json.loads(cache_file.read_text(encoding="utf-8"))
    for receipt_field in ("required_specifier", "installed_version", "remote_python_bin", "wheel_sha256"):
        incomplete = dict(valid_cache)
        del incomplete[receipt_field]
        cache_file.write_text(json.dumps(incomplete), encoding="utf-8")
        repaired, cache_hit, _ = ex._sync_remote_package_cached(
            "mindie-agent", target_host="asc-real-venv", python_bin=base_python,
            discover_python=False, source_root=repo, stage_cache_dir=stage_cache,
            remote_runner=_local_sh_runner, push_file_fn=_local_push,
            entry_point="mindie_agent.workflows.calibrate_stack",
        )
        assert cache_hit is False
        assert repaired.mode == "already_compatible"
        assert repaired.installed_version == "0.2.0"
        assert repaired.remote_python_bin == r1.remote_python_bin
    assert len(pushed) == pushes_before

    # A complete but stale cache record triggers repair of the staged runtime.
    Path(r1.remote_python_bin).unlink()
    repaired, cache_hit, _ = ex._sync_remote_package_cached(
        "mindie-agent", target_host="asc-real-venv", python_bin=base_python,
        discover_python=False, source_root=repo, stage_cache_dir=stage_cache,
        remote_runner=_local_sh_runner, push_file_fn=_local_push,
        entry_point="mindie_agent.workflows.calibrate_stack",
    )
    assert cache_hit is False
    assert repaired.mode == "wheel_installed"
    assert repaired.remote_python_bin is not None and Path(repaired.remote_python_bin).is_file()
    assert len(pushed) > pushes_before

    # Missing worker entry point MUST fail smoke (never falsely certify!).
    with pytest.raises(ex.WheelSyncError) as bad_ep_exc:
        ex._sync_remote_package_cached(
            "mindie-agent",
            target_host="asc-real-venv",
            python_bin=base_python,
            discover_python=False,
            source_root=repo,
            stage_cache_dir=stage_cache,
            remote_runner=_local_sh_runner,
            push_file_fn=_local_push,
            bypass_cache=True,
            entry_point="mindie_agent.workflows.nonexistent_worker",
        )
    assert bad_ep_exc.value.error_code == "REMOTE_SMOKE_FAILED"


@pytest.mark.parametrize(("argv", "module", "entry"), [
    (("python3", "-I", "-m", "mindie_agent.sim.cli", "--"), "mindie_agent.sim", "mindie_agent.sim.cli"),
    (("python3", "-W", "ignore", "-X", "dev", "-m", "mindie_agent.profiler.cli.main"),
     "mindie_agent.profiler", "mindie_agent.profiler.cli.main"),
    (("python3", "--", "runner.py", "-m", "mindie_agent.profiler"), None, None),
    (("python3", "-c", "print('done')", "-m", "mindie_agent.sim"), None, None),
    (("python3", "runner.py", "-m", "mindie_agent.sim"), None, None),
])
def test_l1_exact_python_module_operand(argv, module, entry):
    assert ex._detect_argv_external_module(argv) == module
    assert ex._extract_worker_entry_point(argv) == entry


@pytest.mark.parametrize("engine", ["sim", "profiler"])
def test_l1_dotted_probe_distinguishes_absent_and_broken_parent(tmp_path, engine):
    def runner(_host, command, _cwd, timeout):
        tokens = shlex.split(command)
        # The probe uses -I, which still loads the verification venv's site-packages.
        tokens[1:1] = ["-S", "-B"]
        tokens[-1] = f"import sys; sys.path.insert(0, {str(tmp_path)!r})\n" + tokens[-1]
        process = run_owned(ProcessSpec(tuple(tokens), Deadline.from_timeout(timeout), cwd=tmp_path))
        assert process.exit_code is not None, process.stderr
        return ex.RemoteExecResult(process.exit_code == 0, process.exit_code,
                                   process.stdout.decode(), process.stderr.decode())

    def probe():
        return ex._probe_remote_package("test", f"mindie-{engine}", sys.executable, runner,
                                        entry_point=f"mindie_agent.{engine}.cli", runtime_dependencies=())

    absent = probe()
    assert absent["has_module"] is False
    assert absent["has_entry_point"] is False
    parent = tmp_path / "mindie_agent"
    parent.mkdir()
    (parent / "__init__.py").write_text("import unavailable_w1c_test_dependency\n", encoding="utf-8")
    with pytest.raises(ex.WheelSyncError, match="unavailable_w1c_test_dependency") as raised:
        probe()
    assert raised.value.error_code == "REMOTE_PROBE_FAILED"


@pytest.mark.parametrize("engine", ["sim", "profiler"])
def test_l1_no_pip_engine_archive_closure(tmp_path, engine):
    root = Path(__file__).resolve().parents[2] / "mindie_agent"
    _, members = ex.build_full_package_tarball(root, tmp_path / "engine.tar.gz", engine=engine)
    assert "mindie_agent/__init__.py" in members
    assert "mindie_agent/contracts/__init__.py" in members
    assert "mindie_agent/core/__init__.py" in members
    assert f"mindie_agent/{engine}/__main__.py" in members
    metadata = {name for name in members if not name.startswith("mindie_agent/")}
    assert metadata == ({
        "mindie_agent-0.2.0.dist-info/entry_points.txt", "mindie_agent-0.2.0.dist-info/METADATA",
    } if engine == "sim" else set())
    assert all(name == "mindie_agent/__init__.py" or name.split("/")[1] in {"contracts", "core", engine}
               for name in set(members) - metadata)


@pytest.mark.tier1
@pytest.mark.case_timeout(60)
def test_isolated_sim_bootstrap_survives_wheel_and_no_pip_staging(tmp_path: Path) -> None:
    package = Path(__file__).resolve().parents[2] / "mindie_agent"
    wheel, digest = ex.build_pure_python_wheel("mindie-agent", "0.2.0", package, tmp_path)
    stage = tmp_path / "wheel"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(stage)
    engine = ex._extract_wheel_engine(wheel, tmp_path / "engine", "sim", digest)
    tarball = tmp_path / "sim.tar.gz"
    ex.build_full_package_tarball(engine, tarball, engine="sim")
    with tarfile.open(tarball) as archive:
        archive.extractall(tmp_path / "tar", filter="data")
    check = """
import importlib.metadata, pathlib, sys
root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root))
distribution, = importlib.metadata.distributions(path=[str(root)])
entry, = distribution.entry_points.select(group="mindie_agent.sim.bootstrap", name="builtin")
from mindie_agent.sim.ir.stack_protocol import stack_wire_codec
assert type(stack_wire_codec()) is type(entry.load()())
assert pathlib.Path(sys.modules[entry.module].__file__).is_relative_to(root)
"""
    for root in (stage, tmp_path / "tar"):
        result = run_owned(ProcessSpec(
            argv=(sys.executable, "-I", "-c", check, str(root)), deadline=Deadline.from_timeout(20),
        ))
        assert result.exit_code == 0, result.stderr


def test_offload_digest_binds_the_sim_registration(tmp_path: Path) -> None:
    repo = _make_unified_source_tree(tmp_path / "repo")
    protocol = repo / "mindie_agent/sim/ir/stack_protocol.py"
    protocol.parent.mkdir()
    protocol.write_bytes(b"")
    manifest = repo / "pyproject.toml"
    with pytest.raises(ex.WheelSyncError, match="mindie_agent.sim.bootstrap"):
        ex._compute_local_package_tree_digest("mindie-sim", source_root=repo)
    with manifest.open("a", encoding="utf-8") as out:
        out.write('[project.entry-points."mindie_agent.sim.bootstrap"]\nbuiltin = "mindie_agent.sim.api:first"\n')
    first = ex._compute_local_package_tree_digest("mindie-sim", source_root=repo)
    manifest.write_text(manifest.read_text(encoding="utf-8").replace(":first", ":second"), encoding="utf-8")
    assert ex._compute_local_package_tree_digest("mindie-sim", source_root=repo) != first


def test_l1_no_pip_prefers_verified_wheel_engine_members(tmp_path):
    wheel = tmp_path / "mindie_agent-0.2.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for relative in ("__init__.py", "core/__init__.py", "contracts/__init__.py", "sim/__init__.py",
                         "sim/_data/model_configs/example.json", "profiler/__init__.py"):
            archive.writestr(f"mindie_agent/{relative}", "wheel marker")
    with pytest.raises(ex.WheelSyncError) as raised:
        ex._extract_wheel_engine(wheel, tmp_path / "bad", "sim", "0" * 64)
    assert raised.value.error_code == "WHEEL_DIGEST_MISMATCH"
    source = ex._extract_wheel_engine(wheel, tmp_path / "source", "sim", ex.sha256_file(wheel))
    _, members = ex.build_full_package_tarball(source, tmp_path / "sim.tar.gz", engine="sim")
    assert "mindie_agent/sim/_data/model_configs/example.json" in members
    assert "mindie_agent/profiler/__init__.py" not in members


@pytest.mark.tier0
def test_sync_rejects_broken_source_manifest_before_remote_io(tmp_path: Path) -> None:
    repo = _make_unified_source_tree(tmp_path / "repo")
    package = repo / "mindie_agent"
    (package / "pyproject.toml").write_text("[project\ndependencies = []\n", encoding="utf-8")

    def unexpected_remote(*_args):
        pytest.fail("Malformed source metadata must stop staging before remote I/O")

    with pytest.raises(ex.WheelSyncError, match="Invalid runtime dependency manifest") as raised:
        ex.sync_remote_package(
            "mindie-agent", target_host="build.example", source_root=package,
            remote_runner=unexpected_remote, require_exact_digest=True,
        )
    assert raised.value.error_code == "RUNTIME_DEPENDENCY_METADATA_INVALID"


@pytest.mark.tier1
def test_dependency_wheel_requires_installed_version(tmp_path: Path) -> None:
    module = tmp_path / "example_dependency"
    module.mkdir()
    (module / "__init__.py").write_text("VALUE = 'staged dependency'\n", encoding="utf-8")
    output = tmp_path / "wheels"

    def build_wheel() -> dict[str, str]:
        result = run_owned(ProcessSpec(
            argv=(
                sys.executable, "-B", "-c",
                "import json, sys\n"
                "from pathlib import Path\n"
                "from mindie_agent.offload.executor import WheelSyncError, _build_local_runtime_dep_wheel\n"
                "try:\n"
                "    wheel, digest = _build_local_runtime_dep_wheel('example-dependency>=1', Path(sys.argv[1]))\n"
                "except WheelSyncError as error:\n"
                "    print(json.dumps({'error_code': error.error_code}))\n"
                "else:\n"
                "    print(json.dumps({'wheel': str(wheel), 'digest': digest}))\n",
                str(output),
            ),
            deadline=Deadline.from_timeout(5.0),
            cwd=tmp_path,
            env_overrides=(("PYTHONPATH", os.pathsep.join((str(tmp_path), str(Path(__file__).resolve().parents[2])))),),
        ))
        assert result.exit_code == 0, result.stderr.decode()
        return json.loads(result.stdout)

    assert build_wheel() == {"error_code": "RUNTIME_DEPENDENCY_SOURCE_INVALID"}
    assert not output.exists()

    metadata = tmp_path / "example_dependency-1.4.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: example-dependency\nVersion: 1.4\n", encoding="utf-8",
    )
    built = build_wheel()
    wheel = Path(built["wheel"])
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == built["digest"]
    with zipfile.ZipFile(wheel) as archive:
        assert b"Version: 1.4\n" in archive.read("example_dependency-1.4.dist-info/METADATA")
        assert b"staged dependency" in archive.read("example_dependency/__init__.py")


@pytest.mark.tier0
def test_exact_sync_surfaces_missing_package_tree_before_version_only_reuse(
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "mindie-agent"\nversion = "0.2.0"\ndependencies = []\n',
        encoding="utf-8",
    )
    (tmp_path / "mindie_agent.py").write_text("__version__ = '0.2.0'\n", encoding="utf-8")

    def unexpected_remote(*_args):
        pytest.fail("A version-only remote probe cannot certify a missing local digest")

    with pytest.raises(ex.WheelSyncError) as raised:
        ex.sync_remote_package(
            "mindie-agent", target_host="build.example", source_root=tmp_path,
            remote_runner=unexpected_remote, require_exact_digest=True,
        )
    assert raised.value.error_code == "PACKAGE_ROOT_NOT_FOUND"


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="A forked child holds the managed process pipe open")
def test_local_offload_reports_timeout_after_successful_child_exit(tmp_path: Path) -> None:
    policy = OffloadPolicy(WorkloadTier.T0, "doctor", "local-check", outer_timeout_s=1.0)
    output = tmp_path / "summary.json"
    argv = [
        sys.executable, "-c",
        "import os, time\n"
        "if os.fork() == 0:\n"
        "    time.sleep(5)\n"
        "    os._exit(0)\n"
        "print('child exited', flush=True)\n",
    ]
    receipt = ex.execute_offloaded(policy, route_workload(policy), argv, stdout_json_path=output)
    assert receipt.outcome is OutcomeState.FAILED
    assert receipt.exit_code == int(ExitCode.RUNTIME_ERROR)
    assert receipt.error_code == "TIMEOUT"
    assert receipt.receipt_warning == "child_exit_code=0"
    assert receipt.stdout_text is not None and "child exited" in receipt.stdout_text
    assert not output.exists()


@pytest.mark.tier0
@pytest.mark.parametrize("invalid", [
    {"python_version_info": ["3", 11, 0]},
    {"python_version_info": None},
    {"has_venv": None},
    {"has_pip": "true"},
])
def test_invalid_python_probe_blocks_install_and_upload(tmp_path: Path, invalid: dict) -> None:
    repo = _make_unified_source_tree(tmp_path / "repo")
    calls = []

    def probe_runner(_host, command, _cwd, _timeout):
        calls.append(command)
        assert "python_version_info" in command
        payload = {
            "python_version_info": [3, 12, 0],
            "has_pip": True,
            "has_venv": True,
            "missing_runtime_deps": [],
        }
        payload.update(invalid)
        return ex.RemoteExecResult(True, 0, json.dumps(payload), "")

    def unexpected_push(*_args):
        pytest.fail("Wheel upload requires confirmed Python capabilities")

    with pytest.raises(ex.WheelSyncError) as raised:
        ex.sync_remote_package(
            "mindie-agent", target_host="build.example", source_root=repo,
            discover_python=False, remote_runner=probe_runner, push_file_fn=unexpected_push,
        )
    assert raised.value.error_code == "REMOTE_PYTHON_PROBE_INVALID"
    assert len(calls) == 1
