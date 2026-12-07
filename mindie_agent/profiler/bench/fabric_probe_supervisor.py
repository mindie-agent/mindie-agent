# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Standalone HCCL probe script emission and multi-rank process supervision.

[Role]
  Emit syntax-validated standalone ``torch.distributed`` probe scripts from
  validated ``mindie-fabric-probe-plan/3`` plans and supervise multi-rank probe
  child processes with bounded abort propagation and emergency child reaping.

[Invariants]
  * One failed peer or non-empty abort file terminates every remaining rank
    process within ``cleanup_slice``.
  * ``TimeoutError`` is never swallowed; ``finally`` reaps surviving children
    on both POSIX and Windows.

[Timeouts & Locks]
  Bounded monotonic ``wall_budget_s`` plus Bounded emergency reap window; no
  host locks.

[Side-Effect Policy]
  Writes only ``output_path`` when requested; terminates/reaps only ``procs``.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import pprint
import shutil
import signal
import socket
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Any

from mindie_agent.contracts.ascend_identity import detect_chip_family
from mindie_agent.contracts.ascend_smi import parse_npu_smi_info, parse_npu_smi_topology
from mindie_agent.core.cli_kit import InputPayloadError, load_json_input_file
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.capture import lease_receipt
from mindie_agent.profiler.capture.bundle_verify import (
    trace_aicore_frequency_mhz,
    write_bundle_sha256sums,
)
from mindie_agent.profiler.capture.collector_evidence import (
    collect_text_profile,
    text_profile_output,
)
from mindie_agent.profiler.sources import atomic_io
from mindie_agent.profiler.sources._host_exec import which_native
from mindie_agent.profiler.sources.assets import MAX_JSON_INPUT_BYTES, load_fabric_probe_presets
from mindie_agent.profiler.sources.atomic_io import path_exists
from mindie_agent.profiler.sources.events import ProfilerUsageError
from mindie_agent.profiler.sources.values import bounded_count, bounded_sequence

from .fabric_probe_samples import SPLIT_HELPERS
from .fabric_probe_script_template import PROBE_TEMPLATE

_LOGGER = logging.getLogger(__name__)
_DEFAULTS = load_fabric_probe_presets()["defaults"]

_DEFAULT_DURATION_S = float(_DEFAULTS["default_duration_s"])
_MAX_WORLD = int(_DEFAULTS["max_world_size"])
_ROUND_S = int(_DEFAULTS["round_s_digits"])
_PPRINT_W = int(_DEFAULTS["pprint_width"])
_NT_EMERG_S = float(_DEFAULTS["nt_emergency_s"])
_POSIX_EMERG_S = float(_DEFAULTS["posix_emergency_s"])
_NT_WAIT_MS = int(_DEFAULTS["nt_wait_ms"])
_REAP_SLEEP_S = float(_DEFAULTS["reap_sleep_s"])
_MIN_BUDGET_S = float(_DEFAULTS["min_budget_s"])
_DEFAULT_POLL_S = float(_DEFAULTS["default_poll_s"])
_MAX_POLL_S = float(_DEFAULTS["max_poll_s"])
_CLEAN_SLICE_MAX_S = float(_DEFAULTS["cleanup_slice_max_s"])
_CLEAN_SLICE_FRAC = float(_DEFAULTS["cleanup_slice_fraction"])
_HARD_GRACE_S = float(_DEFAULTS["hard_end_grace_s"])
_SETTLE_GRACE_S = float(_DEFAULTS["settle_grace_s"])
_SETTLE_POLL_S = float(_DEFAULTS["settle_poll_s"])
_WAIT_MAX_S = float(_DEFAULTS["wait_max_s"])
_EXIT_ERR = int(_DEFAULTS["exit_error"])


def _finite_s(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ProfilerUsageError("seconds budget must be a finite number")
    return float(value)


def _build_case_meta(bench_plan_v2: dict[str, Any] | None) -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    if not isinstance(bench_plan_v2, dict):
        return meta
    for case in bench_plan_v2.get("cases") or ():
        if not isinstance(case, dict):
            continue
        key = case.get("canonical_key") if isinstance(case.get("canonical_key"), dict) else {}
        attrs = key.get("op_attrs") if isinstance(key.get("op_attrs"), dict) else {}
        shapes = key.get("canonical_shapes") if isinstance(key.get("canonical_shapes"), dict) else {}
        lookup = "|".join((
            str(attrs.get("tier") or case.get("tier") or ""),
            str(attrs.get("op") or key.get("bench_builder") or ""),
            str(int(shapes.get("bytes") or case.get("work_bytes") or 0)),
            str(attrs.get("timing_mode") or "eager"),
            str(attrs.get("split_style") or ""),
        ))
        meta[lookup] = {
            "case_id": str(case.get("case_id") or ""),
            "canonical_key_digest": str(case.get("canonical_key_digest") or ""),
            "acquisition_uid": str(case.get("acquisition_uid") or ""),
        }
    return meta


def render_fabric_probe_script(
    plan: dict[str, Any],
    *,
    validator: Callable[[dict[str, Any]], dict[str, Any]],
    output_path: str | Path | None = None,
    bench_plan_v2: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validated = validator(plan)
    script = PROBE_TEMPLATE.replace(
        "__PLAN__", pprint.pformat(validated, sort_dicts=True, width=_PPRINT_W)
    )
    script = script.replace(
        "__BENCH_PLAN_V2__",
        pprint.pformat(bench_plan_v2 or {}, sort_dicts=True, width=_PPRINT_W),
    )
    script = script.replace(
        "__CASE_META__",
        pprint.pformat(_build_case_meta(bench_plan_v2), sort_dicts=True, width=_PPRINT_W),
    )
    script = script.replace(
        "__IO_HELPERS__",
        "\n".join(
            inspect.getsource(getattr(atomic_io, name))
            for name in (
                "_cleanup_scope",
                "_retry_cleanup",
                "_recover_fd_inode",
                "_close_owned_fd",
                "_stream_raw",
                "_borrow_stream_fd",
                "_close_stream",
            )
        ),
    )
    script = script.replace("__SPLIT_HELPERS__", SPLIT_HELPERS)
    script = script.replace("__COUNT_HELPER__", inspect.getsource(bounded_count))
    try:
        compile(script, "<fabric_probe>", "exec")
    except SyntaxError as exc:
        raise ProfilerUsageError(
            f"fabric probe script failed syntax validation: {exc}"
        ) from exc
    if output_path is not None:
        atomic_write_text(output_path, script)
    return {
        "schema": "mindie-fabric-probe-script/2",
        "status": "ok",
        "syntax_ok": True,
        "line_count": len(script.splitlines()),
        "output_path": None if output_path is None else str(Path(output_path)),
        "script": script,
    }


def _read_abort_record(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    target = Path(path).absolute()
    if not target.exists():
        return None
    try:
        payload = load_json_input_file(target, max_bytes=MAX_JSON_INPUT_BYTES)
    except InputPayloadError as exc:
        _LOGGER.warning("Could not read the probe abort record: %s", exc)
        return None
    return payload if isinstance(payload, dict) else None


def _process_reaped(proc: Any) -> bool:
    if proc.returncode is None:
        return False
    handle = getattr(proc, "_handle", None) if os.name == "nt" else None
    if isinstance(handle, int) and not isinstance(handle, bool):
        import _winapi

        return _winapi.WaitForSingleObject(int(handle), 0) == 0
    return True


def _force_kill_one(proc: Any) -> None:
    if proc.returncode is not None:
        return
    try:
        terminate_tree = getattr(proc, "terminate_tree", None)
        if callable(terminate_tree):
            terminate_tree(grace_s=0.0)
            return
        proc.kill()
        proc.poll()
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as exc:
        _LOGGER.warning("Could not kill and poll the probe child: %s", exc)
    try:
        if proc.returncode is None and os.name == "nt":
            import _winapi

            _winapi.TerminateProcess(int(proc._handle), 1)
        elif proc.returncode is None:
            pid = getattr(proc, "pid", None)
            if isinstance(pid, int) and pid > 0:
                os.kill(pid, signal.SIGKILL)
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as exc:
        _LOGGER.warning("Could not force-terminate the probe child: %s", exc)


def _poll_win_handle(proc: Any) -> None:
    handle = getattr(proc, "_handle", None) if os.name == "nt" else None
    if not isinstance(handle, int) or isinstance(handle, bool):
        return
    import _winapi

    if _winapi.WaitForSingleObject(int(handle), _NT_WAIT_MS) == 0 and proc.returncode is None:
        proc.returncode = _winapi.GetExitCodeProcess(int(handle))


def _emergency_reap_children(children: Any, hard_end: float) -> None:
    try:
        emerg = _NT_EMERG_S if os.name == "nt" else _POSIX_EMERG_S
        end = max(hard_end, time.monotonic() + emerg)
        pending = list(children)
        while pending and time.monotonic() < end:
            survivors = []
            for proc in pending:
                try:
                    proc.poll()
                except TimeoutError:
                    raise
                except (OSError, RuntimeError) as exc:
                    _LOGGER.warning("Could not poll the probe child during emergency cleanup: %s", exc)
                if _process_reaped(proc):
                    continue
                _force_kill_one(proc)
                _poll_win_handle(proc)
                if not _process_reaped(proc):
                    survivors.append(proc)
            pending = survivors
            if pending:
                time.sleep(max(0.0, min(_REAP_SLEEP_S, end - time.monotonic())))
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as exc:
        _LOGGER.warning("Could not complete emergency probe cleanup: %s", exc)


def supervise_probe_processes(
    procs: Any,
    abort_file: str | Path | None = None,
    wall_budget_s: float = _DEFAULT_DURATION_S,
    poll_interval_s: float = _DEFAULT_POLL_S,
) -> dict[str, Any]:
    """One failed peer stops every remaining rank process."""
    processes = list(
        bounded_sequence(() if procs is None else procs, "processes", _MAX_WORLD)
    )
    if not processes:
        raise ProfilerUsageError("supervisor requires at least one process")
    budget = max(_MIN_BUDGET_S, _finite_s(wall_budget_s))
    poll = max(_MIN_BUDGET_S, min(_finite_s(poll_interval_s), _MAX_POLL_S))
    started = time.monotonic()
    deadline = started + budget
    cleanup_slice = min(_CLEAN_SLICE_MAX_S, _CLEAN_SLICE_FRAC * budget)
    terminate_at = max(started, deadline - cleanup_slice)
    kill_at = max(terminate_at, deadline - 0.5 * cleanup_slice)
    hard_end = deadline + _HARD_GRACE_S
    status = "completed"
    codes: dict[int, int] = {}
    terminated: list[int] = []
    reaped = False

    def poll_once() -> None:
        nonlocal status
        for idx, proc in enumerate(processes):
            code = proc.poll()
            if code is not None:
                codes.setdefault(idx, int(code))
                if code != 0 and status == "completed":
                    status = "peer_aborted"
        if status == "completed" and abort_file and path_exists(str(abort_file)):
            status = "peer_aborted"

    def sleep_bounded(seconds: float, end: float) -> None:
        remaining = min(float(seconds), Deadline.from_monotonic(end).remaining_s())
        if remaining > 0:
            time.sleep(remaining)

    try:
        while True:
            poll_once()
            if status != "completed" or all(proc.poll() is not None for proc in processes):
                break
            if time.monotonic() >= terminate_at:
                break
            sleep_bounded(poll, terminate_at)
        poll_once()
        if status == "completed" and not all(proc.poll() is not None for proc in processes):
            status = "deadline_exceeded"
        if status == "peer_aborted":
            settle_end = min(kill_at, time.monotonic() + _SETTLE_GRACE_S)
            while time.monotonic() < settle_end:
                poll_once()
                if all(proc.poll() is not None for proc in processes):
                    break
                sleep_bounded(min(_SETTLE_POLL_S, poll), settle_end)
        for idx, proc in enumerate(processes):
            if proc.poll() is None:
                terminated.append(idx)
                try:
                    if callable(terminate_tree := getattr(proc, "terminate_tree", None)):
                        terminate_tree(grace_s=max(0.0, min(_SETTLE_GRACE_S, kill_at - time.monotonic())))
                    else:
                        proc.terminate()
                except TimeoutError:
                    raise
                except OSError as exc:
                    _LOGGER.warning("Could not terminate the probe child: %s", exc)
        grace_end = min(kill_at, time.monotonic() + _SETTLE_GRACE_S)
        while time.monotonic() < grace_end:
            poll_once()
            if all(proc.poll() is not None for proc in processes):
                break
            sleep_bounded(min(_SETTLE_POLL_S, poll), grace_end)
        for proc in processes:
            if proc.poll() is None:
                try:
                    _force_kill_one(proc)
                except TimeoutError:
                    raise
                except OSError as exc:
                    _LOGGER.warning("Could not kill the probe child: %s", exc)
        for proc in processes:
            while proc.poll() is None and time.monotonic() < hard_end:
                try:
                    proc.wait(
                        timeout=max(_MIN_BUDGET_S, min(_WAIT_MAX_S, hard_end - time.monotonic()))
                    )
                except TimeoutError:
                    raise
                except TimeoutExpired:
                    continue
                except Exception as exc:
                    _LOGGER.warning("Could not wait for the terminated probe child: %s", exc)
                    break
        reaped = all(proc.poll() is not None and _process_reaped(proc) for proc in processes)
        poll_once()
        for idx, proc in enumerate(processes):
            if idx not in codes and proc.returncode is not None:
                codes[idx] = int(proc.returncode)
        payload: dict[str, Any] = {
            "status": status,
            "exit_code": 0 if status == "completed" else _EXIT_ERR,
            "exit_codes": dict(sorted(codes.items())),
            "terminated_ranks": terminated,
            "elapsed_s": round(time.monotonic() - started, _ROUND_S),
        }
        record = _read_abort_record(abort_file)
        if record is not None:
            payload["abort_record"] = record
        return payload
    finally:
        if not reaped:
            _emergency_reap_children(processes, hard_end)


__all__ = ["render_fabric_probe_script", "supervise_probe_processes"]


_LIVE_COLLECTIVES = frozenset({"all_reduce", "all_gather", "reduce_scatter", "all_to_all", "all_to_all_v"})
_LIVE_SMI_BUDGET_S = 45.0
# torchrun gives its per-rank process groups time to stop after SIGTERM.
_TORCHRUN_CLEANUP_GRACE_S = 40.0


def _live_cases(plan: Mapping[str, Any], caps: Mapping[str, int]) -> list[dict[str, Any]]:
    world = plan["world_size"]
    tiers = {tier["tier"] for tier in plan["tiers"] if tier["ranks"] == list(range(world))}
    cases = []
    seen = set()
    for item in plan["admitted"]:
        op, size = item["op"], item["bytes"]
        if op not in _LIVE_COLLECTIVES or item["tier"] not in tiers:
            continue
        if op in caps and size > caps[op]:
            continue
        if size % (4 * world if op != "all_reduce" else 4):
            continue
        if (op, size) not in seen:
            cases.append({key: item[key] for key in ("op", "bytes", "iterations", "warmup")})
            seen.add((op, size))
    if not cases:
        raise ProfilerUsageError("fabric plan has no admitted full-world collectives")
    return cases


def _resolve_topology_from_text(
    raw_topo: str,
    dies: Sequence[int],
    smi_devices: Sequence[Any] = (),
) -> dict[str, Any] | None:
    """Parse `npu-smi info -t topo` output for the physical interconnect between selected dies."""
    if len(dies) < 2:
        return None
    rows = parse_npu_smi_topology(raw_topo)
    if not rows:
        return None
    phy_to_npu = {dev.phy_id: dev.npu_id for dev in smi_devices}
    id_kind = rows[0].id_kind
    index_by_id = {row.device_id: idx for idx, row in enumerate(rows)}
    indices: list[int] = []
    for die in dies:
        target_id = die if id_kind == "Phy-ID" else phy_to_npu.get(die, die)
        if target_id not in index_by_id:
            return None
        indices.append(index_by_id[target_id])
    links: set[str] = set()
    for i, row_idx in enumerate(indices):
        row = rows[row_idx]
        for j, col_idx in enumerate(indices):
            if i == j or col_idx >= len(row.links):
                continue
            token = row.links[col_idx]
            if token not in ("X", "NA"):
                links.add(token)
    if not links:
        return None
    ordered_links = sorted(links)
    label = (
        f"verified_{ordered_links[0].lower()}"
        if len(ordered_links) == 1
        else "verified_mixed_" + "_".join(link.lower() for link in ordered_links)
    )
    return {
        "topology_label": label,
        "topology_source": "npu_smi_topo",
        "physical_verification": True,
        "observed_links": ordered_links,
    }


def _probe_live_topology(
    dies: Sequence[int],
    output_dir: Path,
    smi_devices: Sequence[Any] = (),
) -> dict[str, Any] | None:
    """Query `npu-smi info -t topo` to verify physical interconnect between selected dies."""
    npu_smi = which_native("npu-smi")
    if npu_smi is None or len(dies) < 2:
        return None
    proc = run_owned(ProcessSpec(
        argv=(str(npu_smi), "info", "-t", "topo"),
        deadline=Deadline.from_timeout(5.0, cleanup_grace_s=1.0),
    ))
    if proc.exit_code != 0 or proc.timed_out:
        _LOGGER.warning("npu-smi info -t topo returned rc=%s timed_out=%s", proc.exit_code, proc.timed_out)
        return None
    raw_topo = proc.stdout.decode("utf-8", errors="replace")
    resolved = _resolve_topology_from_text(raw_topo, dies, smi_devices=smi_devices)
    if resolved is None:
        return None
    atomic_write_text(output_dir / "npu_smi_topo.txt", raw_topo)
    return {**resolved, "topo_log": "npu_smi_topo.txt"}


def run_live_hccl_probe(
    plan: Mapping[str, Any], *, output_dir: str | Path, devices: str | Sequence[int] | None = None,
    sku: str | None = None, driver_version: str | None = None, master_port: int | None = None,
    require_idle_dies: bool = True, emit_release_receipt: bool = True,
) -> dict[str, Any]:
    """Run one admitted local collective sweep and export its rank-0 evidence."""
    from .env_fingerprint import probe_cann_version, probe_driver_version
    from .fabric_probe import _hccl_driver_caps, validate_plan
    from .fabric_probe_fit import fit_p18_hccl_curves

    validated = validate_plan(plan)
    world = validated["world_size"]
    if validated["nodes"] != 1 or world < 2:
        raise ProfilerUsageError("live HCCL requires at least two ranks on one node")
    if any(op not in _LIVE_COLLECTIVES for op in validated["ops"]):
        raise ProfilerUsageError("live HCCL plan contains a collective outside the full-world sweep")
    requested = devices
    if requested is None:
        requested = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    allowed = validated.get("allowed_phy_ids")
    if requested is None:
        requested = allowed
    if requested is None:
        raise ProfilerUsageError("live HCCL requires explicit physical die IDs")
    selected = lease_receipt.parse_phy_id_list(
        requested if isinstance(requested, str) else tuple(requested), field_name="devices",
    )
    dies = selected[:world]
    if len(dies) != world or (allowed is not None and not set(dies) <= set(allowed)):
        raise ProfilerUsageError("live HCCL device selection does not satisfy world size and allowlist")
    executable = which_native("torchrun")
    if executable is None:
        raise ProfilerUsageError("torchrun is required for live HCCL")
    if master_port is not None and not 1 <= master_port <= 65535:
        raise ProfilerUsageError("invalid torchrun master port")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0 if master_port is None else master_port))
        port = sock.getsockname()[1]
    out = Path(output_dir).absolute()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("hccl_receipt.json", "kernel_details.csv", "ASCEND_PROFILER_OUTPUT")):
        raise ProfilerUsageError(f"fabric output already contains a capture: {out}")
    precheck = None
    if require_idle_dies:
        precheck = lease_receipt.verify_idle_dies(
            dies, Deadline.from_timeout(_LIVE_SMI_BUDGET_S), precheck_output=out / "npu_smi_precheck.txt",
            receipt_output=out / "npu_smi_precheck_receipt.json",
        )
    observed_driver = precheck.driver_version if precheck is not None else None
    declared_driver = driver_version if driver_version is not None else validated.get("driver_version")
    version = observed_driver or declared_driver or probe_driver_version()
    declared_sku = sku if sku is not None else validated.get("sku")
    caps = _hccl_driver_caps(declared_sku, declared_driver)
    caps.update(_hccl_driver_caps(declared_sku, version))
    smi_devices: tuple[Any, ...] = ()
    if precheck is not None:
        info = parse_npu_smi_info((out / "npu_smi_precheck.txt").read_text(encoding="utf-8"))
        smi_devices = info.devices
        pairs = {(die.npu_id, die.chip_id) for die in precheck.dies}
        if any(detect_chip_family(row.soc_name) == "A5" for row in info.devices
               if (row.npu_id, row.chip_id) in pairs):
            caps.update(_hccl_driver_caps("A5", version))
    verified_topo = _probe_live_topology(dies, out, smi_devices=smi_devices)
    if "driver_caps_applied" in validated:
        for op, maximum in validated["driver_caps_applied"].items():
            caps[op] = min(maximum, caps[op]) if op in caps else maximum
    cases = _live_cases(validated, caps)
    receipt: dict[str, Any] = {
        "schema_version": "mindie-live-hccl-probe/1", "status": "failed",
        "world_size": world, "devices": list(dies), "driver_caps_applied": caps,
        "driver_version": version, "aic_metrics": "PipeUtilization",
        "aicpu_isolation": validated.get("aicpu_isolation") is True,
        "planned_cases": cases,
        "topology_label": verified_topo["topology_label"] if verified_topo else validated.get("topology_label"),
        "topology_source": verified_topo["topology_source"] if verified_topo else validated.get("topology_source"),
        "physical_verification": bool(verified_topo["physical_verification"]) if verified_topo else bool(validated.get("physical_verification")),
    }
    if verified_topo is not None:
        receipt["observed_links"] = verified_topo["observed_links"]
        receipt["topo_log"] = verified_topo["topo_log"]
    try:
        with tempfile.TemporaryDirectory(prefix=".hccl-", dir=out) as work:
            scratch = Path(work)
            config = scratch / "probe.json"
            runner = scratch / "runner.py"
            atomic_write_text(runner, (
                "from mindie_agent.profiler.bench.fabric_probe_script_template import live_hccl_worker\n"
                "if __name__ == '__main__':\n    raise SystemExit(live_hccl_worker())\n"
            ))
            timeout = float(validated["budget_s"])
            atomic_write_text(config, json.dumps({
                "cases": cases, "devices": dies, "driver_version": version,
                "timeout_s": timeout, "output_dir": str(scratch),
            }))
            pythonpath = [str(Path(__file__).resolve().parents[3])]
            inherited = os.environ.get("PYTHONPATH")
            if inherited:
                pythonpath.append(inherited)
            from .operators_common import discover_custom_op_env_overrides

            custom_env = discover_custom_op_env_overrides()
            hccl_env = [
                *custom_env.items(),
                ("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, dies))),
                ("PYTHONPATH", os.pathsep.join(pythonpath)), ("HCCL_IF_IP", "127.0.0.1"),
                ("HCCL_SOCKET_IFNAME", "lo"), ("GLOO_SOCKET_IFNAME", "lo"),
            ]
            if "HCCL_NPU_SOCKET_PORT_RANGE" not in os.environ:
                npu_port_base = 40000 + (port % 15000)
                hccl_env.append(("HCCL_NPU_SOCKET_PORT_RANGE", f"{npu_port_base}-{npu_port_base + 63}"))
            result = run_owned(ProcessSpec(
                argv=(str(executable), f"--nproc_per_node={world}", "--master_addr=127.0.0.1",
                      f"--master_port={port}", str(runner), str(config)),
                env_overrides=tuple(hccl_env),
                deadline=Deadline.from_timeout(timeout, cleanup_grace_s=_TORCHRUN_CLEANUP_GRACE_S),
            ))
            atomic_write_text(out / "torchrun.log", result.stdout.decode("utf-8", errors="replace")
                              + result.stderr.decode("utf-8", errors="replace"))
            if result.exit_code != 0 or result.timed_out:
                receipt.update(exit_code=result.exit_code, timed_out=result.timed_out, error="torchrun failed")
                return receipt
            exported = text_profile_output(scratch / "profile")
            communication = exported / "communication.json"
            with communication.open(encoding="utf-8") as stream:
                communication_data = json.load(stream)
            if not isinstance(communication_data, dict) or not communication_data:
                raise ProfilerUsageError("rank-0 communication.json contains no communication evidence")
            artifact = collect_text_profile(exported, out)
            artifact["physical_device_ids"] = list(dies)
            if not artifact["pipe_utilization_present"]:
                raise ProfilerUsageError("rank-0 kernel export has no PipeUtilization data")
            shutil.copy2(communication, out / "communication.json")
            curves = json.loads((scratch / "curves.json").read_text(encoding="utf-8"))
            if len(curves) != len(cases):
                raise ProfilerUsageError("torchrun curves do not cover every admitted case")
            kernel_csv_path = out / artifact["relative_path"]
            p18 = fit_p18_hccl_curves(curves, kernel_csv=kernel_csv_path)
            frequency = trace_aicore_frequency_mhz(kernel_csv_path.with_name("trace_view.json"))
            meta = {
                **receipt, "status": "ok", "mode": "eager", "sku": declared_sku, "p18_summary": p18,
                "cann_version": probe_cann_version()["cann_version"],
                "precheck_log": "npu_smi_precheck.txt" if precheck is not None else None,
                "kernel_csvs": [artifact], "kernel_details_sha256": artifact["sha256"],
                "kernel_details_path": artifact["relative_path"],
            }
            if frequency is not None:
                meta["observed_aicore_freq_mhz"] = frequency
            atomic_write_text(out / "hccl_curves.json", json.dumps(curves, indent=2, sort_keys=True) + "\n")
            atomic_write_text(out / "capture_meta.json", json.dumps(meta, indent=2, sort_keys=True) + "\n")
            receipt.update(status="ok", p18_summary=p18, kernel_csvs=[artifact],
                           artifact_dir=str(out), curves_path="hccl_curves.json")
            return receipt
    finally:
        try:
            if emit_release_receipt:
                released = lease_receipt.emit_release_receipt(
                    dies, Deadline.from_timeout(_LIVE_SMI_BUDGET_S), output_path=out / "npu_smi_release_receipt.json",
                    raw_output_path=out / "npu_smi_after.txt",
                )
                receipt["release_receipt"] = released.to_dict()
        except BaseException as exc:
            receipt.update(status="failed", release_error=str(exc))
            raise
        finally:
            atomic_write_text(out / "hccl_receipt.json", json.dumps(receipt, indent=2, sort_keys=True) + "\n")
            write_bundle_sha256sums(out)
