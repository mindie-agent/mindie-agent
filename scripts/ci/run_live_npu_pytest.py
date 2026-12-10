#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Run `@pytest.mark.live_npu` suites remotely via `mindie_agent.coord` + `mindie_agent.remote`.

Dogfoods first-party host registry (`mindie host`), host-side NPU die leasing
(`mindie lease` / `HostQueueClient`), dual-SHA256 `artifact_push`, and MDRP v2
`remote_bash` / `remote_job` subreaper execution — zero orphan `.sh` wrappers
and zero hardcoded host IPs or SSH keys.

Example:
    python3 scripts/ci/run_live_npu_pytest.py \
        --host a5-dev --container msim-s5c-a5 --count 1 \
        -- tests/profiler/test_bench_device_abi.py -ra
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mindie_agent.contracts.ascend_smi import parse_npu_smi_info  # noqa: E402
from mindie_agent.coord.api import LeaseReceipt, LeaseRequest  # noqa: E402
from mindie_agent.coord.host_queue_client import HostQueueClient  # noqa: E402
from mindie_agent.coord.identity import resolve_owner  # noqa: E402
from mindie_agent.coord.machines import load_machines  # noqa: E402
from mindie_agent.core.outcome import Deadline  # noqa: E402
from mindie_agent.core.process import ProcessSpec, run_owned  # noqa: E402
from mindie_agent.remote import (  # noqa: E402
    ContainerMode,
    JobAction,
    RemoteBashRequest,
    RemoteError,
    RemoteJobRequest,
    artifact_push,
    remote_bash,
    remote_job,
)
from mindie_agent.remote.ssh_pool import RpcConnectionPool  # noqa: E402
from mindie_agent.remote.target import resolve_target  # noqa: E402

_CUSTOM_OPP_ENV_SCRIPT = (
    'for f in '
    '$(python3 -c "import importlib.util, os; '
    's=importlib.util.find_spec(\'vllm_ascend\'); '
    'p=os.path.dirname(s.origin) if s and s.origin else \'\'; '
    'print(os.path.join(p, \'_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash\')) if p else None; '
    's2=importlib.util.find_spec(\'fla_npu\'); '
    'p2=os.path.dirname(s2.origin) if s2 and s2.origin else \'\'; '
    'print(os.path.join(p2, \'opp/vendors/fla_npu_transformer/bin/set_env.bash\')) if p2 else None" 2>/dev/null); '
    'do [ -f "$f" ] && . "$f"; done'
)


def _build_worktree_tarball(worktree: Path, out_tar: Path) -> None:
    """Create a deterministic gzipped tarball of HEAD + tracked/untracked worktree changes."""
    tracked = run_owned(
        ProcessSpec(
            argv=("git", "-C", str(worktree), "ls-files", "-z"),
            deadline=Deadline.from_timeout(30.0),
        )
    )
    if tracked.exit_code != 0:
        raise RuntimeError(f"git ls-files failed: {tracked.stderr.decode('utf-8', errors='replace').strip()}")
    untracked = run_owned(
        ProcessSpec(
            argv=("git", "-C", str(worktree), "ls-files", "--others", "--exclude-standard", "-z"),
            deadline=Deadline.from_timeout(30.0),
        )
    )
    if untracked.exit_code != 0:
        raise RuntimeError(
            f"git ls-files --others failed: {untracked.stderr.decode('utf-8', errors='replace').strip()}"
        )
    rel_paths = sorted(
        {
            p
            for raw in (
                tracked.stdout.decode("utf-8", errors="surrogateescape"),
                untracked.stdout.decode("utf-8", errors="surrogateescape"),
            )
            for p in raw.split("\0")
            if p and (worktree / p).is_file()
        }
    )
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in rel_paths:
            tf.add(worktree / rel, arcname=rel, recursive=False)


def _run_remote_cmd(
    target_str: str,
    command: str,
    *,
    pool: RpcConnectionPool,
    timeout_s: float,
    description: str,
) -> tuple[int, str, str]:
    """Execute one remote command to completion via MDRP v2 `remote_bash` + `remote_job`."""
    budget = Deadline.from_timeout(timeout_s)
    res = remote_bash(
        RemoteBashRequest(
            target=target_str,
            command=command,
            cwd="/tmp",
            yield_ms=min(int(timeout_s * 1000), 60_000),
            timeout_ms=int(timeout_s * 1000),
            description=description,
        ),
        pool=pool,
        deadline=budget,
    )
    if res.is_error or res.payload is None:
        raise RuntimeError(f"remote_bash failed ({description}): {res.message or res.original_error}")
    payload = res.payload
    stdout_parts = [str(payload.get("stdout", ""))]
    stderr_parts = [str(payload.get("stderr", ""))]
    job_id = str(payload.get("job_id") or "")
    exit_code = payload.get("exit_code")
    cursor: int | None = None
    while exit_code is None and job_id:
        if budget.remaining_s() <= 0:
            remote_job(
                RemoteJobRequest(action=JobAction.STOP, target=target_str, job_id=job_id),
                pool=pool,
                deadline=Deadline.from_timeout(15.0),
            )
            raise TimeoutError(f"remote command timed out ({description})")
        out_res = remote_job(
            RemoteJobRequest(
                action=JobAction.OUTPUT,
                target=target_str,
                job_id=job_id,
                wait_ms=min(15_000, max(500, int(budget.remaining_s() * 1000))),
                cursor=cursor,
            ),
            pool=pool,
            deadline=budget,
        )
        if out_res.is_error or out_res.payload is None:
            raise RuntimeError(f"remote_job output failed ({description}): {out_res.message or out_res.original_error}")
        op = out_res.payload
        chunk_out = str(op.get("stdout", ""))
        chunk_err = str(op.get("stderr", ""))
        if chunk_out:
            stdout_parts.append(chunk_out)
        if chunk_err:
            stderr_parts.append(chunk_err)
        if isinstance(op.get("next_cursor"), int):
            cursor = op["next_cursor"]
        state = str(op.get("state", ""))
        if op.get("exit_code") is not None:
            exit_code = int(op["exit_code"])
        elif state in {"completed", "failed", "stopped", "cancelled"}:
            status_res = remote_job(
                RemoteJobRequest(action=JobAction.STATUS, target=target_str, job_id=job_id),
                pool=pool,
                deadline=budget,
            )
            if not status_res.is_error and status_res.payload and status_res.payload.get("exit_code") is not None:
                exit_code = int(status_res.payload["exit_code"])
            else:
                exit_code = 1
    return (int(exit_code) if exit_code is not None else 1), "".join(stdout_parts), "".join(stderr_parts)


def _verify_dies_idle(
    target_str: str,
    dies: tuple[int, ...],
    *,
    pool: RpcConnectionPool,
    phase: str,
) -> None:
    """Verify every target physical NPU die reports zero running processes."""
    rc, out, err = _run_remote_cmd(
        target_str,
        "npu-smi info",
        pool=pool,
        timeout_s=30.0,
        description=f"npu-smi {phase}-check",
    )
    if rc != 0:
        raise RuntimeError(f"npu-smi info {phase}-check failed (rc={rc}): {err.strip()}")
    parsed = parse_npu_smi_info(out)
    busy: list[str] = []
    for proc in parsed.processes:
        if proc.npu_id in dies:
            busy.append(f"npu={proc.npu_id} pid={proc.pid} name={proc.process_name}")
    if busy:
        raise RuntimeError(f"NPU dies not idle during {phase}-check: {', '.join(busy)}")


def _build_remote_execution_command(
    *,
    dies_csv: str,
    remote_tar: str,
    remote_dir: str,
    timeout_s: float,
    marker: str,
    pytest_args: list[str],
    container_mode: ContainerMode,
    container: str,
) -> str:
    """Build deterministic remote stage + execute command exporting MINDIE_LIVE_NPU=1."""
    pytest_cmd = " ".join(shlex.quote(a) for a in pytest_args)
    inner_script = (
        f"{_CUSTOM_OPP_ENV_SCRIPT}; "
        f"export MINDIE_LIVE_NPU=1 "
        f"ASCEND_RT_VISIBLE_DEVICES={shlex.quote(dies_csv)} "
        f"MINDIE_ALLOWED_PHY_IDS={shlex.quote(dies_csv)} "
        f"PYTHONPATH={shlex.quote(remote_dir)}; "
        f"cd {shlex.quote(remote_dir)} && "
        f"exec timeout --signal=TERM --kill-after=15 {int(timeout_s)} "
        f"python3 -m pytest -m {shlex.quote(marker)} --no-header {pytest_cmd}"
    )
    if container_mode is not ContainerMode.NONE:
        extract_cmd = (
            f"set -euo pipefail; "
            f"rm -rf {shlex.quote(remote_dir)} && mkdir -p {shlex.quote(remote_dir)} && "
            f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote_dir)} && "
            f"rm -f {shlex.quote(remote_tar)}"
        )
        return f"{extract_cmd} && bash -c {shlex.quote(inner_script)}"

    # Host SSH + docker exec: stream tarball directly into container so containers without
    # a host /tmp bind-mount still stage and execute cleanly.
    stage_in_container = (
        f"rm -rf {shlex.quote(remote_dir)} && mkdir -p {shlex.quote(remote_dir)} && "
        f"tar -xzf - -C {shlex.quote(remote_dir)}"
    )
    return (
        f"set -euo pipefail; "
        f"docker exec -i {shlex.quote(container)} bash -c {shlex.quote(stage_in_container)} < {shlex.quote(remote_tar)} && "
        f"rm -f {shlex.quote(remote_tar)} && "
        f"docker exec "
        f"-e MINDIE_LIVE_NPU=1 "
        f"-e ASCEND_RT_VISIBLE_DEVICES={shlex.quote(dies_csv)} "
        f"-e MINDIE_ALLOWED_PHY_IDS={shlex.quote(dies_csv)} "
        f"-e PYTHONPATH={shlex.quote(remote_dir)} "
        f"-w {shlex.quote(remote_dir)} "
        f"{shlex.quote(container)} bash -c {shlex.quote(inner_script)}"
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live NPU pytest via MindIE host registry, coord NPU lease, and MDRP v2 remote."
    )
    parser.add_argument("--host", required=True, help="Registered MindIE host alias (see `mindie host list`).")
    parser.add_argument("--container", default="", help="Override Ascend container name (defaults to bound container).")
    parser.add_argument("--worktree", default=str(_REPO_ROOT), help="Local git worktree to stage (default: repo root).")
    parser.add_argument("--count", type=int, default=1, help="Number of NPU dies to lease when --devices is omitted.")
    parser.add_argument("--devices", default="", help="Optional comma-separated explicit physical NPU IDs.")
    parser.add_argument("--marker", default="live_npu", help="Pytest -m marker expression (default: live_npu).")
    parser.add_argument("--timeout", type=float, default=300.0, help="Hard timeout seconds for pytest run.")
    parser.add_argument("--no-lease", action="store_true", help="Skip HostQueue lease (requires explicit --devices).")
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER, help="Arguments passed after `--` to pytest.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    pytest_args = list(args.pytest_args)
    if pytest_args and pytest_args[0] == "--":
        pytest_args = pytest_args[1:]
    if not pytest_args:
        pytest_args = [
            "tests/workflows/test_profile_capture_live_npu.py",
            "tests/profiler",
            "tests/sim/test_stage_e_foundation_live_npu.py",
            "tests/sim/runtime/test_math_constraints_live_npu.py",
            "tests/scripts/test_stage_e_closure_clis_live_npu.py",
            "-ra",
        ]

    worktree = Path(args.worktree).resolve()
    explicit_devices = tuple(int(d.strip()) for d in args.devices.split(",") if d.strip())
    if args.no_lease and not explicit_devices:
        print("ERROR: --no-lease requires explicit --devices", file=sys.stderr)
        return 2

    registry = load_machines()
    record = registry.get(args.host)
    if record is None:
        print(f"ERROR: host alias {args.host!r} not found; register with `mindie host add`", file=sys.stderr)
        return 2
    target_spec = resolve_target(args.host)
    container = args.container or target_spec.container_name or (record.container or "")
    if not container and target_spec.container_mode is ContainerMode.NONE:
        print(f"ERROR: no bound container for {args.host!r}; pass --container or run `mindie container bind`", file=sys.stderr)
        return 2

    hq: HostQueueClient | None = None
    lease: LeaseReceipt | None = None
    pool = RpcConnectionPool()
    run_id = f"mindie_live_pytest_{uuid.uuid4().hex[:10]}"
    remote_tar = f"/tmp/{run_id}.tar.gz"
    remote_dir = f"/tmp/{run_id}"

    try:
        if args.no_lease:
            dies = explicit_devices
        else:
            hq = HostQueueClient(registry=registry)
            req = LeaseRequest(
                host_alias=args.host,
                owner=resolve_owner("live_npu_pytest"),
                mode="exclusive",
                requested_count=0 if explicit_devices else max(1, int(args.count)),
                requested_devices=explicit_devices,
                heartbeat_ttl_s=max(360.0, float(args.timeout) + 120.0),
                estimated_duration_s=float(args.timeout),
            )
            lease = hq.submit_acquire(req)
            dies = tuple(int(d) for d in lease.allowed_phy_ids)
            print(f"[live-npu] Acquired lease {lease.lease_id} on {args.host} dies={dies}")

        _verify_dies_idle(args.host, dies, pool=pool, phase="pre")

        tmp_parent = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
        tmp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="mindie_live_stage_", dir=str(tmp_parent)) as stage_dir:
            local_tar = Path(stage_dir) / f"{run_id}.tar.gz"
            _build_worktree_tarball(worktree, local_tar)
            artifact_push(target_spec, local_tar, remote_tar, overwrite=True, pool=pool)

        dies_csv = ",".join(str(d) for d in dies)
        host_cmd = _build_remote_execution_command(
            dies_csv=dies_csv,
            remote_tar=remote_tar,
            remote_dir=remote_dir,
            timeout_s=args.timeout,
            marker=args.marker,
            pytest_args=pytest_args,
            container_mode=target_spec.container_mode,
            container=container,
        )
        rc, out, err = _run_remote_cmd(
            args.host,
            host_cmd,
            pool=pool,
            timeout_s=args.timeout + 60.0,
            description=f"live_npu pytest dies={dies_csv}",
        )
        if out:
            sys.stdout.write(out)
        if err:
            sys.stderr.write(err)
        _verify_dies_idle(args.host, dies, pool=pool, phase="post")
        return rc
    finally:
        try:
            try:
                cleanup_cmd = f"rm -rf {shlex.quote(remote_dir)} {shlex.quote(remote_tar)}"
                if target_spec.container_mode is ContainerMode.NONE and container:
                    cleanup_cmd = (
                        f"{cleanup_cmd} && "
                        f"docker exec {shlex.quote(container)} rm -rf {shlex.quote(remote_dir)}"
                    )
                cleanup_rc, _cleanup_out, cleanup_err = _run_remote_cmd(
                    args.host,
                    cleanup_cmd,
                    pool=pool,
                    timeout_s=20.0,
                    description="cleanup remote stage",
                )
                if cleanup_rc != 0:
                    print(
                        f"[live-npu] cleanup warning (rc={cleanup_rc}): {cleanup_err.strip()}",
                        file=sys.stderr,
                    )
            except TimeoutError:
                raise
            except (OSError, RuntimeError, RemoteError) as exc:
                print(f"[live-npu] cleanup warning: {exc}", file=sys.stderr)
        finally:
            if hq is not None and lease is not None and lease.lease_id:
                hq.release(
                    lease.host_alias,
                    lease_id=lease.lease_id,
                    coordination_epoch=lease.coordination_epoch,
                    fence_token=lease.fence_token or None,
                    quiet=True,
                )
                print(f"[live-npu] Released lease {lease.lease_id}")
            pool.close_all()


if __name__ == "__main__":
    raise SystemExit(main())
