# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Preflight Ascend placements, acquire live evidence under a HostQueue fence, and score it.

Run from the authorized container session with an authority-exported lease and
read-only G2 inputs. A mindie-l4-live-reference/1 document seals the matrix, wheel,
per-cell build evidence, case plans and G1 allowlists. R3 additionally seals a
separate timing-free request file and, before scoring, its prediction freeze and
custodian release. Paths in seals are relative to the document that owns them.

Bench children provide canonical OpMeasurement wires and the ordered raw
rank receipts for each timed leaf. Each rank receipt carries integer-ns
samples, source locator, raw seal, lineage, clock band and physical cut.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import socket
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import ZipFile

if TYPE_CHECKING:
    from mindie_agent.contracts.ir import MeasurementProvenance, TimedLeaf
    from mindie_agent.coord.host_queue_client import HostQueueClient
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import OwnedProcess
    from mindie_agent.core.result import CancellationToken

REPO = Path(__file__).resolve().parents[2]
FAMILIES = ("A2", "A3", "A5")
MAX_JSON = 128 * 1024 * 1024
HASH = re.compile(r"[a-f0-9]{64}")
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
DEFAULT_MATRIX = Path(__file__).with_name("live_matrix.json")
DRIVER_INFO = "/usr/local/Ascend/driver/version.info"
A5_ALARMED_HOST = "a5-172-168-18-1"
A5_ALARMED_DIES = {4, 6}  # 80F78C03 / ACSQ_check_fail
A5_APPROVED_DIES = {0, 1, 2, 3}
IDLE_HBM_LIMIT_MB = {"A2": 4096, "A3": 4096, "A5": 6144}


class Unavailable(RuntimeError):
    """A required production capability or sealed input is unavailable."""


@dataclass(frozen=True, slots=True)
class Fence:
    host: str
    lease_id: str
    owner: str
    epoch: str
    token: int
    container: str
    devices: tuple[int, ...]
    ports: tuple[int, ...]
    canonical_host_id: str
    visible: str

    @property
    def kwargs(self) -> dict:
        return {
            "lease_id": self.lease_id,
            "coordination_epoch": self.epoch,
            "fence_token": self.token,
        }

    @property
    def identity(self) -> dict:
        return {
            "lease_id_sha256": digest(self.lease_id),
            "fence_sha256": digest([self.epoch, self.token]),
            "rank_to_phy": list(self.devices),
            "host": self.host,
            "container": self.container,
        }


@dataclass(frozen=True, slots=True)
class Placement:
    cell: str
    wave: str
    host: str
    family: str
    container: str
    sku: str
    devices: tuple[int, ...] | None
    topology: str


@dataclass(frozen=True, slots=True)
class Session:
    root: Path
    wheel_sha256: str
    commit: str
    reference: Path
    cli: Path
    python: Path
    fence: Fence
    lease_file: Path
    cancel: CancellationToken


def ensure(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(MAX_JSON + 1)
    ensure(len(raw) <= MAX_JSON, "evidence exceeds the bounded JSON reader")
    result = json.loads(raw)
    ensure(isinstance(result, dict), "expected a JSON object")
    return result


def write(path: Path, item: dict) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(item, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(value: object) -> str:
    from mindie_agent.contracts.digest import canonical_sha256

    return canonical_sha256(value)


def sha(path: Path) -> str:
    from mindie_agent.core.io import sha256_file

    return sha256_file(path)


def tree_seal(root: Path, pattern: str = "*") -> dict:
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(root.rglob(pattern))
    ensure(not any(path.is_symlink() for path in files), f"symlink in truth tree: {root.name}")
    entries = [(path.relative_to(root).as_posix(), sha(path)) for path in files if path.is_file()]
    return {"files": len(entries), "tree_sha256": digest(entries)}


def pod_seal(path: Path) -> dict:
    world_sizes: set[int] = set()
    rows = size = 0
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            checksum.update(line)
            size += len(line)
            rows += 1
            world_sizes.add(json.loads(line)["world_size"])
    return {
        "bytes": size,
        "rows": rows,
        "world_sizes": sorted(world_sizes),
        "sha256": checksum.hexdigest(),
    }


def primitive_captures(root: Path) -> list[str]:
    tables = read(root / "primitives/manifest.json")["tables"]
    expected = {f"P{number:02d}" for number in range(1, 21)}
    captures = []
    for sku, table in sorted(tables.items()):
        if table["calibrated"]:
            primitives = read(root / "primitives" / table["file"])["primitives"]
            ensure(
                {key.split("_", 1)[0] for key in primitives} == expected
                and len(primitives) == len(expected)
                and all(primitives.values())
                and table["calibrated_primitive_count"] > 0,
                f"incomplete P01–P20 primitive capture: {sku}",
            )
            captures.append(sku)
    return captures


def truth_locator(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    ensure(
        not Path(name).is_absolute() and path.is_relative_to(root.resolve()),
        "reusable hardware truth locator escapes its root",
    )
    return path


def check_truth_asset(name: str, source: dict, observed: dict) -> None:
    expected = {key: value for key, value in source.items() if key != "path"}
    ensure(observed == expected, f"reusable hardware truth differs: {name}")


def verify_hardware_truth(doc: dict, data_root: Path, repo: Path = REPO) -> dict:
    """Build the receipt exclusively from the preserved files and committed seals."""
    manifest = doc["reusable_hardware_truth"]
    sources = manifest["hardware_truth_reused"]
    canonical = sources["canonical_sim_json"]
    canonical_root = truth_locator(repo, canonical["path"])
    check_truth_asset(
        "canonical_sim_json",
        canonical,
        tree_seal(canonical_root, "*.json") | {"primitive_captures": primitive_captures(canonical_root)},
    )
    pod = sources["a5_dt_pod_historical_collectives"]
    check_truth_asset(
        "a5_dt_pod_historical_collectives", pod, pod_seal(truth_locator(data_root, pod["path"]))
    )
    campaign = sources["a5_multinode_full_coverage"]
    check_truth_asset(
        "a5_multinode_full_coverage", campaign, tree_seal(truth_locator(data_root, campaign["path"]))
    )
    return {
        "state": "verified",
        "hardware_truth_reused": sources,
        "subgraph_recollection_targets": manifest["subgraph_recollection_targets"],
    }


def guard_truth_receipt(out: Path, data_root: Path) -> None:
    output = out.resolve()
    ensure(
        not output.is_relative_to(data_root.resolve())
        and not output.is_relative_to(REPO / "mindie_agent/sim/_data"),
        "write the hardware truth receipt outside the evidence roots",
    )


def hardware_truth(args: argparse.Namespace) -> int:
    doc, _ = matrix(args.matrix)
    data_root = args.data_root or Path(doc["reusable_hardware_truth"]["archive_root"])
    guard_truth_receipt(args.out, data_root)
    report = verify_hardware_truth(doc, data_root)
    write(args.out, report)
    return 0


def sealed_path(root: Path, ref: dict) -> Path:
    path = (root / ref["path"]).resolve()
    ensure(
        not Path(ref["path"]).is_absolute() and path.is_relative_to(root.resolve()),
        "sealed evidence locator escapes its owner directory",
    )
    ensure(
        HASH.fullmatch(ref["sha256"]) and sha(path) == ref["sha256"], "sealed file SHA-256 mismatch"
    )
    return path


def private_directory(path: Path) -> Path:
    path = path.resolve()
    checkout = Path(__file__).resolve().parents[2]
    ensure(
        not (checkout / ".git").exists() or not path.is_relative_to(checkout),
        "live receipts require a private directory outside the checkout",
    )
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    return path


def command(
    argv: tuple[str, ...],
    timeout: float,
    *,
    cwd: Path | None = None,
    env: dict | None = None,
    cancel: CancellationToken | None = None,
    logs: Path | None = None,
) -> bytes:
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import ProcessSpec, run_owned

    if timeout <= 0:
        raise TimeoutError("command deadline elapsed")
    result = run_owned(
        ProcessSpec(
            argv,
            Deadline.from_timeout(timeout, cleanup_grace_s=10),
            cwd=cwd,
            env_overrides=tuple((env or {}).items()),
            cancel_token=cancel,
            env_unset=("PYTHONPATH", "PYTHONHOME"),
            max_capture_bytes=4 * 1024 * 1024,
        )
    )
    if logs is not None:
        logs.with_suffix(".stdout").write_bytes(result.stdout)
        logs.with_suffix(".stderr").write_bytes(result.stderr)
    if result.timed_out:
        raise TimeoutError(f"{Path(argv[0]).name} reached its wall budget")
    if (
        result.exit_code
        or result.exit_code is None
        or result.stdout_truncated
        or result.stderr_truncated
    ):
        raise Unavailable(
            f"{Path(argv[0]).name} failed or returned an incomplete receipt (exit {result.exit_code})"
        )
    return result.stdout


def matrix(path: Path) -> tuple[dict, dict[str, Placement]]:
    doc = read(path)
    ensure(doc["schema"] == "mindie-l4-live-matrix/1", "unexpected live matrix schema")
    targets = doc["reusable_hardware_truth"]["subgraph_recollection_targets"]
    placements = {}
    for row in doc["cells"]:
        cell, alias = row["id"], row["host"]
        host = doc["hosts"][alias]
        ensure(LABEL.fullmatch(cell) and cell not in placements, "invalid or duplicate matrix ID")
        ensure(
            LABEL.fullmatch(alias) and LABEL.fullmatch(host["container"]),
            "invalid host or container alias",
        )
        if "jump" in host:
            ensure(LABEL.fullmatch(host["jump"]), "invalid SSH jump alias")
        ensure(
            host["family"] in FAMILIES and row["wave"] in {"R1", "R2", "R3"},
            "unsupported placement",
        )
        devices = None if row["devices"] is None else tuple(row["devices"])
        ensure(
            devices is None
            or (
                devices
                and len(set(devices)) == len(devices)
                and all(type(n) is int and 0 <= n < 256 for n in devices)
            ),
            "matrix requires a unique ordered Phy-ID vector",
        )
        validate_host_devices(doc, alias, devices)
        if row["wave"] in {"R1", "R2"}:
            ensure(
                row["stage"] == targets[row["wave"]]["stage"]
                and targets[row["wave"]]["case_kind"] == "subgraph",
                "R1/R2 placements must collect model subgraphs",
            )
        placements[cell] = Placement(
            cell,
            row["wave"],
            alias,
            host["family"],
            host["container"],
            host["sku"],
            devices,
            row["topology"],
        )
    ensure(placements, "empty live matrix")
    return doc, placements


def reference(path: Path) -> dict:
    doc = read(path)
    ensure(doc["schema"] == "mindie-l4-live-reference/1", "invalid external live reference schema")
    ensure(
        re.fullmatch(r"[a-f0-9]{40}", doc["candidate_commit"])
        and HASH.fullmatch(doc["wheel_sha256"]),
        "candidate commit and wheel digest are required",
    )
    ensure(
        sha(Path(__file__)) == doc["harness_sha256"],
        "live harness revision differs from the frozen reference",
    )
    return doc


def ssh(doc: dict, host: str, *argv: str) -> bytes:
    jump = doc["hosts"][host].get("jump")
    route = () if jump is None else ("-J", jump)
    ensure(
        all(
            LABEL.fullmatch(arg)
            or arg in {"-i", "-m", "-t", DRIVER_INFO, "/proc/self/ns/pid", "/proc/sys/kernel/random/boot_id"}
            for arg in argv
        ),
        "SSH probe requires fixed arguments",
    )
    return command(
        ("ssh", "-oBatchMode=yes", "-oConnectTimeout=5", *route, host, *argv),
        doc["budgets"]["probe_seconds"],
    )


def validate_host_devices(
    doc: dict, host: str, devices: tuple[int, ...] | None
) -> set[int] | None:
    approved = doc["hosts"][host].get("approved_dies")
    if host == A5_ALARMED_HOST:
        ensure(
            devices is None or not A5_ALARMED_DIES.intersection(devices),
            "alarmed A5 dies 4 and 6 are excluded (80F78C03 / ACSQ_check_fail)",
        )
        approved = A5_APPROVED_DIES if approved is None else A5_APPROVED_DIES.intersection(approved)
    if approved is None:
        return None
    ensure(devices is None or set(devices) <= set(approved), "Phy-ID outside the approved range")
    return set(approved)


def driver_identity(raw: str, family: str, expected: dict[str, str]) -> list[str]:
    """Use only the named manifest fields. Package versions can differ from the driver."""
    fields = {"release": "Version", "build": "Innerversion"}
    if expected.keys() - fields.keys():
        raise Unavailable("invalid driver pin in host matrix")
    identity = []
    for key, label in fields.items():
        if key == "build" and family != "A3" and key not in expected:
            continue
        values = [line.partition("=")[2].strip() for line in raw.splitlines() if line.startswith(label + "=")]
        if len(values) != 1 or not LABEL.fullmatch(values[0]) or values[0].lower() == "unknown":
            raise Unavailable(f"{family} driver requires a single {label} value")
        if key in expected and values[0] != expected[key]:
            raise Unavailable(f"{family} driver {key} differs from the host matrix")
        identity.append(values[0])
    return identity


def verify_driver(doc: dict, host: str, family: str) -> list[str]:
    expected = doc["hosts"][host].get("driver", {})
    if family != "A3" and not expected:
        return []
    return driver_identity(ssh(doc, host, "cat", DRIVER_INFO).decode(), family, expected)


def verify_a3_smi_driver(raw: str, installed: str) -> None:
    """The left token identifies the utility. Version on the right is the running driver."""
    from mindie_agent.contracts.ascend_smi import parse_npu_smi_driver_version

    running = parse_npu_smi_driver_version(raw)
    if running is None:
        raise Unavailable("missing or ambiguous npu-smi driver identity")
    if running != installed:
        raise Unavailable("running driver differs from installed Version")


def fresh_devices(
    doc: dict, host: str, devices: tuple[int, ...] | None, family: str, minimum_mb: int
) -> list[dict]:
    from mindie_agent.coord.npu_smi_parser import HbmFallbackSample, parse_npu_smi

    approved = validate_host_devices(doc, host, devices)
    driver = verify_driver(doc, host, family)
    snapshots = []
    for sample in range(2):
        if sample:
            time.sleep(doc["budgets"]["idle_sample_interval_seconds"])
        raw = ssh(doc, host, "npu-smi", "info").decode()
        if family == "A3":
            verify_a3_smi_driver(raw, driver[0])
        if not re.search(
            r"Process\s+id|No running processes|\bPID\b[^|\r\n]*\|\s*Process name", raw, re.IGNORECASE
        ):
            raise Unavailable("npu-smi process inventory is absent")
        observed = parse_npu_smi(raw)
        missing_hbm = {
            item.npu_id
            for item in observed
            if not item.vram_free_observed
            and item.chip_family == family
            and item.health == "OK"
            and item.aicore_util_pct == 0
            and not item.processes
            and (approved is None or item.phy_id in approved)
            and (devices is None or item.phy_id in devices)
        }
        usage_samples = {
            npu_id: HbmFallbackSample(
                npu_id, 0, ssh(doc, host, "npu-smi", "info", "-t", "usages", "-i", str(npu_id)).decode()
            )
            for npu_id in sorted(missing_hbm)
        }
        if usage_samples:
            observed = parse_npu_smi(raw, hbm_fallbacks=usage_samples)
        eligible = {
            item.phy_id: item
            for item in observed
            if (approved is None or item.phy_id in approved)
            and item.chip_family == family
            and item.health == "OK"
            and item.aicore_util_pct == 0
            and not item.processes
            and 0 <= item.hbm_used_mb <= IDLE_HBM_LIMIT_MB[family]
            and item.hbm_free_mb >= minimum_mb
            and item.vram_free_observed
        }
        if devices is not None and not set(devices) <= eligible.keys():
            raise Unavailable("leased Phy-ID is missing, busy, unhealthy or lacks HBM headroom")
        if not eligible:
            raise Unavailable("no healthy idle dies with fresh HBM evidence")
        selected = sorted(eligible) if devices is None else devices
        snapshots.append(
            {
                "utc": datetime.now(UTC).isoformat(),
                "smi_sha256": digest(raw),
                "driver": driver,
                "devices": [
                    {
                        "phy": phy,
                        "card": eligible[phy].package_id,
                        "soc": eligible[phy].soc_name,
                        "free_mb": eligible[phy].hbm_free_mb,
                        "used_mb": eligible[phy].hbm_used_mb,
                    }
                    for phy in selected
                ],
            }
        )
        if usage_samples:
            snapshots[-1]["hbm_usages_sha256"] = {
                str(npu_id): digest(sample.stdout) for npu_id, sample in usage_samples.items()
            }
    left, right = (
        {item["phy"]: (item["card"], item["soc"]) for item in snap["devices"]} for snap in snapshots
    )
    if devices is not None and left != right or not left.keys() & right.keys():
        raise Unavailable("dual idle observations lack a stable Phy-ID/card/SKU inventory")
    return snapshots


def authority() -> HostQueueClient:
    from mindie_agent.coord.api import DEFAULT_HOST_STATE_DIR
    from mindie_agent.coord.host_queue_client import HostQueueClient

    return HostQueueClient(host_state_dir=DEFAULT_HOST_STATE_DIR)


def pending(rows: list[dict]) -> bool:
    return any(row["state"] != "verified" for row in rows)


def preflight(args: argparse.Namespace) -> int:
    from mindie_agent.core.outcome import MindieCoreError

    doc, placements = matrix(args.matrix)
    client = authority()
    bound = args.reference is not None and args.lease is not None
    ensure(
        bound or (args.reference is None and args.lease is None),
        "preflight needs both reference and lease to bind a launch",
    )
    if bound:
        return bound_preflight(args, doc, placements, client)
    rows = []
    for alias, host in sorted(doc["hosts"].items()):
        if host["family"] != args.sku_family:
            continue
        result = {"host": alias, "priority": host.get("priority", "required")}
        try:
            status = client.status(alias, timeout_s=doc["budgets"]["probe_seconds"])
            ensure(status["ok"], "authoritative HostQueue status unavailable")
            samples = fresh_devices(doc, alias, None, args.sku_family, 1)
            result.update(
                state="verified",
                occupancy=samples,
                map_sha256=hashlib.sha256(ssh(doc, alias, "npu-smi", "info", "-m")).hexdigest(),
                topology_sha256=hashlib.sha256(
                    ssh(doc, alias, "npu-smi", "info", "-t", "topo")
                ).hexdigest(),
                authority_initialized=status["initialized"],
                active_leases=sum(row["state"] == "active" for row in status["leases"]),
            )
            if "container" in host:
                info = json.loads(ssh(doc, alias, "docker", "inspect", host["container"]))[0]
                result.update(image=info["Image"], device_mappings=info["HostConfig"]["Devices"])
        except (MindieCoreError, Unavailable, TimeoutError, KeyError, ValueError) as exc:
            result.update(state="unrun", reason=type(exc).__name__)
        rows.append(result)
    write(
        args.out,
        {
            "schema": "mindie-l4-preflight/1",
            "scope": "read_only_host_readiness",
            "launch_admission": "unrun",
            "sku_family": args.sku_family,
            "hosts": rows,
        },
    )
    return int(not rows or pending(rows))


def bound_preflight(
    args: argparse.Namespace, doc: dict, placements: dict[str, Placement], client: HostQueueClient
) -> int:
    from mindie_agent.core.outcome import MindieCoreError

    ref = reference(args.reference)
    ensure(
        sha(args.matrix) == sha(sealed_path(args.reference.parent, ref["matrix"])),
        "preflight matrix differs from frozen reference",
    )
    fence, _ = lease_file(args.lease)
    verify_fence(client, fence)
    rows = []
    for cell in select_cells(args, doc, placements, fence):
        key = cell["id"]
        try:
            spec = ref["cells"][key]
            build = read(sealed_path(args.reference.parent, spec["build"]))
            evidence = verify_build(doc, placements[key], build, args.reference.parent, fence)
            ensure(spec["port"] in fence.ports, "frozen service port is outside the lease")
            rows.append({"cell_id": key, "state": "verified", "build": evidence})
        except (MindieCoreError, Unavailable, TimeoutError, OSError, ValueError, KeyError) as exc:
            rows.append({"cell_id": key, "state": "unrun", "reason": type(exc).__name__})
    write(
        args.out,
        {
            "schema": "mindie-l4-preflight/1",
            "scope": "authoritative_lease_and_installed_build",
            "wheel_installation": "pending_run",
            "lease": fence.identity,
            "cells": rows,
        },
    )
    return int(pending(rows))


def lease_file(path: Path) -> tuple[Fence, dict]:
    from mindie_agent.profiler.capture.lease_receipt import parse_lease_receipt

    ensure(path.stat().st_mode & 0o077 == 0, "authority lease file requires private permissions")
    raw = read(path)
    lease = parse_lease_receipt(raw)
    ensure(
        raw["state"] == "active"
        and raw["mode"] == "exclusive"
        and not raw["resources_released"]
        and not raw.get("receipt_unconfirmed"),
        "exclusive active authority lease required",
    )
    ensure(
        lease["nnodes"] == 1 and lease["node_rank"] == 0,
        "gang execution requires coordinated node sessions",
    )
    slug = lease["host"]
    ensure(
        isinstance(slug, str) and not slug.startswith("localhost") and LABEL.fullmatch(slug),
        "authority lease requires a named physical host",
    )
    ensure(datetime.fromisoformat(raw["expires_at"]) > datetime.now(UTC), "authority lease expired")
    return Fence(
        slug,
        lease["lease_id"],
        raw["owner"],
        lease["coordination_epoch"],
        lease["fence_token"],
        lease["container"],
        tuple(lease["allowed_phy_ids"]),
        tuple(raw["service_ports"]),
        raw["canonical_host_id"],
        lease["ascend_rt_visible_devices"],
    ), raw


def verify_fence(client: HostQueueClient, fence: Fence) -> None:
    machine = client.resolve_machine(fence.host)
    ensure(
        machine.ssh_host.lower() not in {"local", "localhost", "127.0.0.1", "::1"}
        and machine.canonical_host_id == fence.canonical_host_id,
        "lease resolves to a different or local HostQueue host",
    )
    status = client.status(fence.host, lease_id=fence.lease_id)
    ensure(
        status["ok"] and status["coordination_epoch"] == fence.epoch and len(status["leases"]) == 1,
        "authority did not confirm the lease epoch and ID",
    )
    row = status["leases"][0]
    expected = (
        fence.lease_id,
        fence.owner,
        "active",
        "exclusive",
        fence.token,
        fence.container,
        list(fence.devices),
        list(fence.ports),
    )
    observed = tuple(
        row[key]
        for key in (
            "lease_id",
            "owner",
            "state",
            "mode",
            "fence_token",
            "container_name",
            "allowed_phy_ids",
            "service_ports",
        )
    )
    ensure(
        observed == expected and row["expires_at"] > time.time(),
        "HostQueue live binding differs from supplied lease or expired",
    )


def renewal_loop(
    client: HostQueueClient,
    fence: Fence,
    stop: threading.Event,
    cancel: CancellationToken,
    interval: int,
) -> None:
    from mindie_agent.core.outcome import MindieCoreError

    while not stop.wait(interval):
        try:
            renewed = client.heartbeat(fence.host, **fence.kwargs)
            ensure(
                renewed.state == "active" and renewed.fence_token == fence.token,
                "renewed fence changed",
            )
            ensure(
                datetime.fromisoformat(renewed.expires_at) > datetime.now(UTC),
                "renewed lease expired",
            )
        except (MindieCoreError, TimeoutError, OSError, ValueError):
            cancel.cancel("authoritative HostQueue heartbeat failed")
            return


def candidate_install(wheel: Path, root: Path, wheel_hash: str) -> tuple[Path, Path]:
    ensure(sha(wheel) == wheel_hash, "candidate wheel differs from G2 digest")
    venv = root / "venv"
    command((sys.executable, "-I", "-m", "venv", "--system-site-packages", str(venv)), 90)
    python, cli = venv / "bin/python", venv / "bin/mindie"
    command(
        (
            str(python),
            "-I",
            "-m",
            "pip",
            "--disable-pip-version-check",
            "install",
            "--no-index",
            "--no-deps",
            "--ignore-installed",
            str(wheel),
        ),
        90,
        cwd=root,
    )
    origin = command(
        (str(python), "-I", "-c", "import mindie_agent; print(mindie_agent.__file__)"), 15, cwd=root
    )
    package = Path(origin.decode().strip()).resolve().parent
    ensure(
        package.is_relative_to(venv) and cli.is_file(),
        "candidate import or console script is outside fresh venv",
    )
    with ZipFile(wheel) as archive:
        files = [
            item
            for item in archive.infolist()
            if item.filename.startswith("mindie_agent/") and not item.is_dir()
        ]
        ensure(files, "candidate wheel has empty production package")
        for item in files:
            path = (package.parent / item.filename).resolve()
            ensure(
                path.is_relative_to(package)
                and sha(path) == hashlib.sha256(archive.read(item)).hexdigest(),
                "installed wheel file differs",
            )
    return python, cli


def verify_build(doc: dict, row: Placement, build: dict, root: Path, fence: Fence) -> dict:
    ensure(
        build["sku"] == row.sku
        and build["topology"] == row.topology
        and build["devices"] == list(fence.devices),
        "G1 SKU, topology or physical rank vector differs from the selected placement",
    )
    host_id = ssh(doc, row.host, "cat", "/proc/sys/kernel/random/boot_id").strip()
    container_ns = ssh(
        doc, row.host, "docker", "exec", row.container, "readlink", "/proc/self/ns/pid"
    ).strip()
    ensure(
        Path("/proc/sys/kernel/random/boot_id").read_bytes().strip() == host_id
        and os.readlink("/proc/self/ns/pid").encode() == container_ns,
        "run must execute inside the authorized host/container namespace",
    )
    container = json.loads(ssh(doc, row.host, "docker", "inspect", row.container))[0]
    ensure(
        container["State"]["Running"] and container["Image"] == build["image"],
        "container build differs",
    )
    min_hbm = build["minimum_free_hbm_mb"]
    ensure(type(min_hbm) is int and min_hbm > 0, "positive per-die HBM budget required")
    samples = fresh_devices(doc, row.host, fence.devices, row.family, min_hbm)
    observed_soc = {entry["soc"] for entry in samples[-1]["devices"]}
    ensure(
        observed_soc == {build["observed_soc"]},
        "fresh NPU identity differs from the qualified build",
    )
    for field, argv in (("map_sha256", ("-m",)), ("topology_sha256", ("-t", "topo"))):
        raw = ssh(doc, row.host, "npu-smi", "info", *argv)
        ensure(
            hashlib.sha256(raw).hexdigest() == build[field],
            "fresh device mapping or link topology differs",
        )
    roles = set(build["files"])
    ensure(
        {"sdk", "opp", "runtime", "toolchain", "clock"} <= roles,
        "G1 lacks required runtime/build identity",
    )
    for ref in build["files"].values():
        sealed_path(root, ref)
    current = build["installed_files"]
    ensure(
        {"sdk", "opp", "runtime", "toolchain", "clock"} <= current.keys(),
        "qualified installed runtime files are missing",
    )
    for ref in current.values():
        path = Path(ref["path"])
        ensure(
            path.is_absolute() and sha(path) == ref["sha256"],
            "installed toolchain or runtime file differs",
        )
    return {
        "image": build["image"],
        "sku": row.sku,
        "topology": row.topology,
        "occupancy": samples,
        "build_sha256": digest(build),
    }


def taint_set(root: Path, ref: dict) -> set[str]:
    taint = read(sealed_path(root, ref))
    values = taint["digests"]
    ensure(
        taint["schema"] == "mindie-l4-taint/1"
        and values
        and all(HASH.fullmatch(value) for value in values),
        "sealed nonempty taint/lineage digest inventory required",
    )
    return set(values)


def allowlist(root: Path, spec: dict, wheel: str, build_hash: str) -> dict[str, dict]:
    from mindie_agent.contracts.codec import decode
    from mindie_agent.contracts.ir import RealizedBinding

    permit = read(sealed_path(root, spec["dispatch_allowlist"]))
    tainted = taint_set(root, spec["taint"])
    ensure(
        permit["schema"] == "mindie-l4-untimed-dispatch/1"
        and permit["wheel_sha256"] == wheel
        and permit["build_sha256"] == build_hash
        and permit["entries"],
        "G1 dispatch admission lacks build binding",
    )
    entries = {}
    for item in permit["entries"]:
        case = item["case_sha256"]
        supplied = {
            item[key] for key in ("case_sha256", "execution_sha256", "raw_sha256", "source_sha256")
        }
        supplied.update(item["lineage_sha256"])
        ensure(
            all(HASH.fullmatch(value) for value in supplied) and not supplied & tainted,
            "G1 dispatch admission is tainted",
        )
        ensure(
            item["timed"] is False and item["status"] == "qualified" and case not in entries,
            "G1 needs one successful untimed dispatch for each case",
        )
        ensure(item["raw"]["sha256"] == item["raw_sha256"], "untimed raw trace digest differs")
        sealed_path(root, item["raw"])
        leaf_bindings = item["realized_by_leaf"]
        ensure(
            leaf_bindings and all(leaf_bindings.values()), "G1 dispatch has an uncovered timed leaf"
        )
        bindings = tuple(
            decode(wire, expect=RealizedBinding)
            for members in leaf_bindings.values()
            for wire in members
        )
        ensure(
            bindings
            and all(
                binding.proof.trace_id
                and binding.proof.numerics_passed
                and binding.proof.symbols_in_order
                and binding.proof.provider_build
                and HASH.fullmatch(binding.proof.loaded_binary_sha256)
                for binding in bindings
            ),
            "qualified native RealizedBinding is missing",
        )
        entries[case] = item
    return entries


def bench(session: Session, cell: dict, spec: dict, build: dict, job: Path, timeout: int) -> Path:
    from mindie_agent.contracts.codec import decode
    from mindie_agent.contracts.ir import ExecutionPlan
    from mindie_agent.profiler.bench.campaign_runner import load_campaign_plan

    base = session.reference.parent
    plan = sealed_path(base, spec["plan"])
    execution = read(sealed_path(base, spec["execution"]))
    ensure(
        execution["plan_sha256"] == sha(plan), "ExecutionPlan seal does not bind the public plan"
    )
    cases = load_campaign_plan(plan)["cases"]
    ensure(
        all(
            case["canonical_key"]["kind"] == "subgraph"
            and len(case["nodes"]) >= 2
            and any(node["kind"] == "operator" for node in case["nodes"])
            for case in cases
        ),
        "R1/R2 timing is reserved for composed model subgraphs",
    )
    admitted = allowlist(base, spec, session.wheel_sha256, build["build_sha256"])
    keys = {case["canonical_key_digest"] for case in cases}
    ensure(
        keys == admitted.keys() == execution["cases"].keys()
        and len(keys) == len(cases)
        and len(keys) <= cell["maximum_keys"],
        "planned cases differ from exact G1 allowlist or shard budget",
    )
    world = len(session.fence.devices)
    for key, wire in execution["cases"].items():
        ensure(
            digest(wire) == admitted[key]["execution_sha256"], "G1 ExecutionPlan identity differs"
        )
        exact = decode(wire, expect=ExecutionPlan)
        ensure(
            exact.world_ranks == tuple(range(world)),
            "launcher world differs from ExecutionPlan.world_ranks",
        )
        ensure(
            admitted[key]["realized_by_leaf"].keys() == {leaf.id for leaf in exact.timed_leaves},
            "G1 dispatch allowlist differs from the compiled timed leaves",
        )
    port = spec["port"]
    ensure(port in session.fence.ports, "rendezvous port is outside the authority lease")
    summary = job / "summary.json"
    argv = (
        str(session.cli),
        "profiler",
        "bench",
        "run-plan",
        "--plan",
        str(plan),
        "--campaign-dir",
        str(job / "store"),
        "--stage",
        cell["stage"],
        "--world-size",
        str(world),
        "--lease-file",
        str(session.lease_file),
        "--cache-partition",
        "train",
        "--force-remeasure",
        "--out",
        str(summary),
    )
    if world > 1:
        launch = (
            str(session.python),
            "-I",
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            f"--nproc-per-node={world}",
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
            "--no-python",
        )
        argv = (*launch, *argv, "--master-addr", "127.0.0.1", "--master-port", str(port))
    command(
        argv,
        timeout,
        cwd=job,
        env={"ASCEND_RT_VISIBLE_DEVICES": session.fence.visible},
        cancel=session.cancel,
        logs=job / "profiler",
    )
    return summary


def requests(path: Path, cell: dict) -> dict:
    plan = read(path)
    ensure(
        set(plan)
        == {"schema", "cell_id", "model", "checkpoint_sha256", "tokenizer_sha256", "requests"}
        and plan["schema"] == "mindie-l4-r3-input/1"
        and plan["cell_id"] == cell["id"]
        and plan["model"] == cell["model"],
        "R3 ingress requires the exact timing-free input schema",
    )
    ensure(
        HASH.fullmatch(plan["checkpoint_sha256"]) and HASH.fullmatch(plan["tokenizer_sha256"]),
        "R3 checkpoint and tokenizer identity required",
    )
    entries = plan["requests"]
    ensure(
        len(entries) >= cell["concurrency"]
        and len({entry["id"] for entry in entries}) == len(entries),
        "R3 request stream is incomplete or has duplicate IDs",
    )
    for entry in entries:
        ensure(
            set(entry) == {"id", "prompt_token_ids", "output_tokens", "arrival_offset_ms", "seed"},
            "unexpected field in timing-free R3 request",
        )
        ensure(
            LABEL.fullmatch(entry["id"])
            and len(entry["prompt_token_ids"]) == cell["prompt_tokens"]
            and all(type(token) is int and token >= 0 for token in entry["prompt_token_ids"])
            and entry["output_tokens"] == cell["output_tokens"]
            and type(entry["seed"]) is int
            and type(entry["arrival_offset_ms"]) is int
            and entry["arrival_offset_ms"] >= 0,
            "R3 token geometry or planned arrival differs",
        )
    offsets = [entry["arrival_offset_ms"] for entry in entries]
    ensure(offsets == sorted(offsets) and offsets[0] == 0, "R3 arrival order is not canonical")
    if cell["traffic"] == "repeated_prefix":
        ensure(
            entries[0]["prompt_token_ids"][:1024] == entries[1]["prompt_token_ids"][:1024],
            "R3 repeated-prefix control lacks an identical prefix",
        )
    if cell["traffic"] == "mixed_prefill_decode":
        ensure(offsets[-1] > 0, "R3 mixed load requires staggered arrivals")
    return plan


def token_stream(
    port: int,
    request: dict,
    model: str,
    start: float,
    deadline: Deadline,
    cancel: CancellationToken,
) -> dict:
    due = start + request["arrival_offset_ms"] / 1000
    while time.monotonic() < due and not cancel.is_cancelled:
        if deadline.is_expired():
            raise TimeoutError("R3 arrival exceeded its wall budget")
        time.sleep(min(0.2, max(0.0, due - time.monotonic())))
    if cancel.is_cancelled:
        raise Unavailable("R3 lease renewal failed")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=min(10, deadline.remaining_s()))
    payload = {
        "model": model,
        "prompt": request["prompt_token_ids"],
        "max_tokens": request["output_tokens"],
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "temperature": 0,
        "seed": request["seed"],
    }
    tokens, terminal = [], None
    began = time.monotonic_ns()
    try:
        conn.request(
            "POST",
            "/v1/completions",
            body=json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        ensure(response.status == 200, "serving rejected the sealed R3 request")
        while not deadline.is_expired() and not cancel.is_cancelled:
            line = response.readline(1024 * 1024)
            if not line or line.startswith(b"data: [DONE]"):
                break
            if not line.startswith(b"data: "):
                continue
            (choice,) = json.loads(line[6:])["choices"]
            ids = choice.get("token_ids") or []
            ensure(len(ids) <= 1, "serving combined token IDs in one client timestamp")
            if ids:
                tokens.append({"id": ids[0], "seen_ns": time.monotonic_ns() - began})
            terminal = choice.get("finish_reason") or terminal
    finally:
        conn.close()
    ensure(
        len(tokens) == request["output_tokens"]
        and terminal == "length"
        and not cancel.is_cancelled,
        "R3 completion lacks the exact visible token IDs or completion boundary",
    )
    return {"id": request["id"], "status": "completed", "client_start_ns": began, "tokens": tokens}


def server_ready(
    port: int, server: OwnedProcess, deadline: Deadline, cancel: CancellationToken
) -> None:
    while server.poll() is None and not deadline.is_expired() and not cancel.is_cancelled:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                return
        except TimeoutError:
            raise
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(0.5)
    raise Unavailable("owned R3 service did not become ready under its fence")


def drain_log(pipe, path: Path) -> None:
    remaining = 4 * 1024 * 1024
    with path.open("wb") as stream:
        while data := pipe.read(65536):
            if remaining:
                stream.write(data[:remaining])
                remaining -= min(len(data), remaining)


def stream_batch(
    port: int, plan: dict, launch: dict, cell: dict, deadline: Deadline, cancel: CancellationToken
) -> list[dict]:
    with ThreadPoolExecutor(max_workers=cell["concurrency"]) as pool:
        started = time.monotonic()
        futures = [
            pool.submit(token_stream, port, req, launch["served_model"], started, deadline, cancel)
            for req in plan["requests"]
        ]
        return [future.result() for future in futures]


def clear_prefix_cache(port: int) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("POST", "/reset_prefix_cache")
        if conn.getresponse().status != 200:
            raise Unavailable("serving cannot establish matching prefix state")
    finally:
        conn.close()


def capture_batches(
    session: Session, plan: dict, launch: dict, cell: dict, job: Path, port: int, deadline: Deadline
) -> tuple[list[dict], list[dict]]:
    client = stream_batch(port, plan, launch, cell, deadline, session.cancel)
    clear_prefix_cache(port)
    toggler = (str(session.cli), "profiler", "capture", "http")
    endpoint = ("--endpoint", f"http://127.0.0.1:{port}", "--timeout-s", "30", "--output")
    command(
        (*toggler, "start", *endpoint, str(job / "capture-start.json")),
        min(35, deadline.remaining_s()),
        cwd=job,
        cancel=session.cancel,
        logs=job / "capture-start",
    )
    try:
        profiled = stream_batch(port, plan, launch, cell, deadline, session.cancel)
    finally:
        command(
            (*toggler, "stop", *endpoint, str(job / "capture-stop.json")),
            35,
            cwd=job,
            logs=job / "capture-stop",
        )
    return client, profiled


def serve(session: Session, cell: dict, spec: dict, job: Path, timeout: int) -> Path:
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import SpawnSpec, spawn_owned

    base = session.reference.parent
    path = sealed_path(base, spec["inputs"])
    plan = requests(path, cell)
    launch = read(sealed_path(base, spec["launch"]))
    ensure(
        launch["model"] == cell["model"]
        and launch["precision"] == cell["precision"]
        and launch["rank_to_phy"] == list(session.fence.devices),
        "R3 launch recipe differs from matrix",
    )
    ensure(
        plan["checkpoint_sha256"] == sha(Path(launch["checkpoint_manifest"]))
        and plan["tokenizer_sha256"] == sha(Path(launch["tokenizer_file"])),
        "R3 resident checkpoint or tokenizer changed",
    )
    executable = Path(launch["executable"])
    ensure(
        executable.is_absolute() and sha(executable) == launch["executable_sha256"],
        "serving executable differs",
    )
    ensure(
        all(isinstance(arg, str) and arg for arg in launch["argv"]),
        "serving recipe requires typed argv",
    )
    ensure(
        not any(
            arg.split("=", 1)[0] in {"--host", "--port", "--profiler-config"}
            for arg in launch["argv"]
        ),
        "serving recipe overrides a fenced endpoint or capture directory",
    )
    port = spec["port"]
    ensure(port in session.fence.ports, "R3 service port is outside the authority lease")
    with socket.socket() as guard:
        guard.bind(("127.0.0.1", port))
    capture = {
        "profiler": "torch",
        "torch_profiler_dir": str(job / "trace"),
        "torch_profiler_with_stack": False,
    }
    argv = (
        str(executable),
        "serve",
        launch["checkpoint"],
        *launch["argv"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--profiler-config",
        json.dumps(capture),
    )
    deadline = Deadline.from_timeout(timeout)
    env = (("ASCEND_RT_VISIBLE_DEVICES", session.fence.visible),)
    spawn = SpawnSpec(argv, cwd=job, env_overrides=env, env_unset=("PYTHONPATH", "PYTHONHOME"))
    with spawn_owned(spawn) as proc, ThreadPoolExecutor(max_workers=2) as pool:
        logs = (
            pool.submit(drain_log, proc.stdout, job / "server.stdout"),
            pool.submit(drain_log, proc.stderr, job / "server.stderr"),
        )
        try:
            server_ready(port, proc, deadline, session.cancel)
            warmup = launch["warmup"]
            ensure(
                set(warmup)
                == {"id", "prompt_token_ids", "output_tokens", "arrival_offset_ms", "seed"}
                and warmup["output_tokens"] > 1
                and warmup["prompt_token_ids"]
                not in [row["prompt_token_ids"] for row in plan["requests"]],
                "separate R3 warmup input required",
            )
            token_stream(
                port, warmup, launch["served_model"], time.monotonic(), deadline, session.cancel
            )
            clear_prefix_cache(port)
            client, profiled = capture_batches(session, plan, launch, cell, job, port, deadline)
        finally:
            proc.terminate_tree(grace_s=10)
        for log in logs:
            log.result(timeout=10)
    trace = job / "trace"
    ensure(
        trace.is_dir() and any(path.is_file() for path in trace.rglob("*")),
        "R3 device trace is missing",
    )
    summary = job / "serving.json"
    write(
        summary,
        {
            "schema": "mindie-l4-r3-acquisition/1",
            "status": "completed",
            "input_sha256": sha(path),
            "requests": client,
            "profiled_requests": profiled,
            "capture_start_sha256": sha(job / "capture-start.json"),
            "capture_stop_sha256": sha(job / "capture-stop.json"),
        },
    )
    return summary


def run_cell(doc: dict, session: Session, placement: Placement, cell: dict, spec: dict) -> dict:
    from mindie_agent.core.outcome import MindieCoreError

    key = placement.cell
    result = {
        "cell_id": key,
        "candidate_commit": session.commit,
        "wheel_sha256": session.wheel_sha256,
        "fence": session.fence.identity,
    }
    job = session.root / key
    job.mkdir(mode=0o700)
    try:
        if session.cancel.is_cancelled:
            raise Unavailable("authoritative renewal lost")
        build = read(sealed_path(session.reference.parent, spec["build"]))
        evidence = verify_build(doc, placement, build, session.reference.parent, session.fence)
        result["build"] = evidence
        if placement.wave == "R3":
            child = serve(session, cell, spec, job, doc["budgets"]["serving_seconds"])
        else:
            child = bench(session, cell, spec, evidence, job, doc["budgets"]["bench_seconds"])
        if session.cancel.is_cancelled:
            raise Unavailable("acquisition crossed a failed authority renewal")
        result.update(state="collected", child={"path": child.name, "sha256": sha(child)})
    except (MindieCoreError, Unavailable, ImportError, FileNotFoundError, TimeoutError) as exc:
        result.update(state="unrun", reason=type(exc).__name__)
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
        result.update(state="failed", reason=type(exc).__name__)
    write(job / "receipt.json", result)
    return result


def select_cells(
    args: argparse.Namespace, doc: dict, items: dict[str, Placement], fence: Fence
) -> list[dict]:
    validate_host_devices(doc, fence.host, fence.devices)
    chosen = set(args.cell or ())
    selected = []
    for cell in doc["cells"]:
        row = items[cell["id"]]
        if (
            row.family != args.sku_family
            or row.host != fence.host
            or row.container != fence.container
        ):
            continue
        if (
            chosen
            and row.cell not in chosen
            or row.devices is not None
            and row.devices != fence.devices
        ):
            continue
        selected.append(cell)
    ensure(
        selected and (not chosen or chosen == {cell["id"] for cell in selected}),
        "lease does not cover the requested ordered Phy-ID placement and container",
    )
    return selected


def run(args: argparse.Namespace) -> int:
    from mindie_agent.core.outcome import MindieCoreError
    from mindie_agent.core.process import new_cancellation_token

    root = private_directory(args.out)
    ref = reference(args.reference)
    doc, placements = matrix(args.matrix)
    matrix_path = sealed_path(args.reference.parent, ref["matrix"])
    ensure(sha(matrix_path) == sha(args.matrix), "run matrix differs from frozen reference")
    command_budget = doc["budgets"]
    fence, raw_lease = lease_file(args.lease)
    selected = select_cells(args, doc, placements, fence)
    client = authority()
    verify_fence(client, fence)
    first = client.heartbeat(fence.host, **fence.kwargs)
    ensure(
        first.state == "active" and first.fence_token == fence.token,
        "initial renewal did not retain the fence",
    )
    lease_path = root / "lease.private.json"
    raw_lease["expires_at"] = first.expires_at
    write(lease_path, raw_lease)
    cancel, stop = new_cancellation_token(), threading.Event()
    heartbeat = threading.Thread(
        target=renewal_loop, args=(client, fence, stop, cancel, command_budget["heartbeat_seconds"])
    )
    heartbeat.start()
    rows, release = [], "unconfirmed"
    try:
        python, cli = candidate_install(args.wheel.resolve(), root, ref["wheel_sha256"])
        session = Session(
            root,
            ref["wheel_sha256"],
            ref["candidate_commit"],
            args.reference.resolve(),
            cli,
            python,
            fence,
            lease_path,
            cancel,
        )
        for cell in selected:
            scope = ref["cells"].get(cell["id"])
            if scope is None:
                rows.append(
                    {
                        "cell_id": cell["id"],
                        "state": "unrun",
                        "reason": "sealed cell inputs missing",
                    }
                )
                continue
            verify_fence(client, fence)
            rows.append(run_cell(doc, session, placements[cell["id"]], cell, scope))
    except (MindieCoreError, Unavailable, TimeoutError, OSError, ValueError) as exc:
        rows.append({"state": "unrun", "reason": type(exc).__name__})
    finally:
        try:
            cleaned_at = time.monotonic()
            fresh_devices(doc, fence.host, fence.devices, args.sku_family, 1)
            ensure(
                time.monotonic() - cleaned_at < command_budget["cleanup_seconds"],
                "drain exceeded cleanup budget",
            )
            verify_fence(client, fence)
            stop.set()
            heartbeat.join(timeout=15)
            ensure(not heartbeat.is_alive(), "authority heartbeat did not drain")
            confirmation = client.release(fence.host, **fence.kwargs, settle=True)
            ensure(
                confirmation.resources_released and confirmation.state == "released",
                "authority release unconfirmed",
            )
            release = "confirmed"
        except (MindieCoreError, Unavailable, TimeoutError, OSError, ValueError):
            release = "unconfirmed"
        finally:
            stop.set()
            heartbeat.join(timeout=15)
            lease_path.unlink(missing_ok=True)
            write(
                root / "run.json",
                {
                    "schema": "mindie-l4-live-run/1",
                    "lease": fence.identity,
                    "release": release,
                    "results": rows,
                },
            )
    return int(release != "confirmed" or any(row["state"] != "collected" for row in rows))


def quantile(values: list[float], fraction: float) -> float:
    ensure(values, "empty measured population")
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def compare_bound(lower_ns: int, measured_ns: float, uncertainty_ns: int) -> None:
    ensure(
        type(lower_ns) is int
        and lower_ns > 0
        and type(uncertainty_ns) is int
        and uncertainty_ns >= 0,
        "invalid frozen lower bound or clock tolerance",
    )
    ensure(
        type(measured_ns) in (int, float) and math.isfinite(measured_ns) and measured_ns > 0,
        "missing positive measurement on the bound's physical cut",
    )
    ensure(lower_ns <= measured_ns + uncertainty_ns, "L* exceeds the same-cut measurement")


def locate_receipt(root: Path, cell: str) -> Path:
    candidates = [
        path
        for path in (root / cell / "receipt.json", *root.glob(f"*/{cell}/receipt.json"))
        if path.is_file()
    ]
    if not candidates:
        raise Unavailable("child job receipt absent")
    ensure(
        len(candidates) == 1 and candidates[0].resolve().is_relative_to(root.resolve()),
        "multiple or escaping child job receipts",
    )
    return candidates[0]


def read_child(root: Path, row: Placement, ref: dict) -> tuple[dict, Path, dict]:
    receipt = locate_receipt(root, row.cell)
    envelope = read(receipt)
    if envelope["state"] == "unrun":
        raise Unavailable("acquisition marked unrun")
    ensure(envelope["state"] == "collected", "acquisition reports failure")
    ensure(
        (envelope["cell_id"], envelope["candidate_commit"], envelope["wheel_sha256"])
        == (row.cell, ref["candidate_commit"], ref["wheel_sha256"]),
        "child is not bound to the G2 candidate",
    )
    ensure(
        (envelope["fence"]["host"], envelope["fence"]["container"]) == (row.host, row.container),
        "child host or container changed",
    )
    ranks = tuple(envelope["fence"]["rank_to_phy"])
    ensure(row.devices is None or row.devices == ranks, "child rank placement drifted")
    run_doc = read(receipt.parent.parent / "run.json")
    ensure(
        run_doc["schema"] == "mindie-l4-live-run/1"
        and run_doc["release"] == "confirmed"
        and envelope in run_doc["results"]
        and envelope["fence"] == run_doc["lease"],
        "child lacks a confirmed fenced run and drain/release receipt",
    )
    child = sealed_path(receipt.parent, envelope["child"])
    return envelope, child, read(child)


def binding_shape(wire: dict) -> dict:
    proof = {key: value for key, value in wire["proof"].items() if key != "trace_id"}
    return {key: value for key, value in wire.items() if key != "__schema__"} | {"proof": proof}


def score_rank(
    row: dict, job: Path, bound: dict, provenance: MeasurementProvenance, banned: set[str]
) -> dict:
    ensure(
        row["status"] == "completed" and row["source_locator"],
        "unsuccessful or untraceable rank measurement",
    )
    raw = row["raw"]
    sealed_path(job, raw)
    lineage = {raw["sha256"], *row["lineage_sha256"]}
    ensure(
        all(HASH.fullmatch(value) for value in lineage) and not lineage & banned,
        "tainted rank lineage",
    )
    samples = row["samples_ns"]
    ensure(
        samples and all(type(ns) is int and ns > 0 for ns in samples),
        "rank samples must be positive integer ns",
    )
    ensure(
        row["boundary_id"] == bound["boundary_id"]
        and row["clock_band"] == provenance.clock_band == bound["clock_band"],
        "rank physical cut or clock drift",
    )
    ensure(
        provenance.installed_sdk_sha256 == bound["installed_sdk_sha256"]
        and provenance.source_build_sha256 == bound["source_build_sha256"],
        "rank runtime identity differs",
    )
    compare_bound(bound["lower_ns"], min(samples), bound["clock_tolerance_ns"])
    return {"rank": row["rank"], "raw_sha256": raw["sha256"], "samples_ns": samples}


def score_measurement(
    item: dict,
    envelope: dict,
    job: Path,
    permit: dict,
    leaf: TimedLeaf,
    banned: set[str],
    bounds: dict,
) -> dict:
    from mindie_agent.contracts.codec import decode
    from mindie_agent.contracts.ir import OpMeasurement

    ensure(item["status"] == "completed", "leaf did not finish all required rank attempts")
    measurement = decode(item["measurement"], expect=OpMeasurement)
    witness = measurement.provenance
    case = measurement.case_sha256
    ensure(measurement.leaf == leaf, "observed timed leaf differs from the sealed ExecutionPlan")
    evidence = {
        case,
        measurement.execution_sha256,
        permit["source_sha256"],
        *item["lineage_sha256"],
    }
    ensure(
        all(HASH.fullmatch(value) for value in evidence) and not evidence & banned,
        "tainted acquisition lineage",
    )
    ensure(
        item["split"] == "train"
        and measurement.cache_partition == "train"
        and witness.wheel_sha256 == envelope["wheel_sha256"]
        and witness.environment_sha256 == measurement.env_sha256
        and digest(witness.lease_receipt_id) == envelope["fence"]["lease_id_sha256"]
        and item["fence_sha256"] == envelope["fence"]["fence_sha256"],
        "candidate, build, split or fence mismatch",
    )
    realized = item["measurement"]["realized"]
    ensure(
        measurement.execution_sha256 == permit["execution_sha256"]
        and measurement.realized
        and all(binding.proof.trace_id for binding in measurement.realized)
        and [binding_shape(value) for value in realized]
        == [binding_shape(value) for value in permit["realized_by_leaf"][leaf.id]],
        "measured RealizedBinding differs from admitted untimed dispatch",
    )
    ranks = measurement.leaf.member_ranks
    devices = envelope["fence"]["rank_to_phy"]
    ensure(
        all(0 <= rank < len(devices) for rank in ranks)
        and witness.physical_rank_ids == tuple(devices[rank] for rank in ranks),
        "physical timed member ranks drifted",
    )
    rank_rows = item["ranks"]
    ensure(
        tuple(row["rank"] for row in rank_rows) == ranks,
        "missing, duplicated or reordered child rank receipts",
    )
    observations = [
        score_rank(row, job, bounds["cases"][case][str(row["rank"])], witness, banned)
        for row in rank_rows
    ]
    samples = tuple(
        max(repeat) for repeat in zip(*(row["samples_ns"] for row in observations), strict=True)
    )
    p50, p90 = quantile(list(samples), 0.5), quantile(list(samples), 0.9)
    ensure(
        samples == measurement.samples_ns
        and p50 == measurement.p50_ns
        and p90 == measurement.p90_ns,
        "leaf timing differs from the per-repeat rank max and nearest-rank quantiles",
    )
    bound = bounds["leaves"][case][measurement.leaf.id]
    ensure(
        item["boundary_id"] == bound["boundary_id"] and witness.clock_band == bound["clock_band"],
        "critical-path bound crosses the observed leaf cut or clock",
    )
    compare_bound(bound["lower_ns"], min(samples), bound["clock_tolerance_ns"])
    return {
        "case_sha256": case,
        "leaf_id": measurement.leaf.id,
        "state": "verified",
        "ranks": observations,
        "samples": len(samples),
        "p50_ns": p50,
        "p90_ns": p90,
        "lower_ns": bound["lower_ns"],
    }


def score_bench(root: Path, spec: dict, envelope: dict, child: dict, job: Path) -> tuple[str, dict]:
    from mindie_agent.contracts.codec import decode
    from mindie_agent.contracts.ir import ExecutionPlan

    ensure(
        child["schema"] == "mindie-l4-bench-child/1" and child["status"] == "completed",
        "candidate lacks a canonical completed measurement receipt",
    )
    build = read(sealed_path(root, spec["build"]))
    ensure(digest(build) == envelope["build"]["build_sha256"], "child build differs from G1")
    admitted = allowlist(root, spec, envelope["wheel_sha256"], digest(build))
    bounds = read(sealed_path(root, spec["bounds"]))
    execution = read(sealed_path(root, spec["execution"]))
    ensure(
        bounds["schema"] == "mindie-l4-physical-bounds/1"
        and bounds["plan_sha256"]
        == execution["plan_sha256"]
        == child["plan_sha256"]
        == spec["plan"]["sha256"]
        and admitted.keys() == execution["cases"].keys(),
        "child or bounds does not bind the original plan",
    )
    leaves = {
        (case, leaf.id): leaf
        for case, wire in execution["cases"].items()
        for leaf in decode(wire, expect=ExecutionPlan).timed_leaves
    }
    ensure(
        leaves
        and leaves.keys()
        == {(case, leaf_id) for case, items in bounds["leaves"].items() for leaf_id in items},
        "physical rubric does not cover the exact leaf partition",
    )
    banned = taint_set(root, spec["taint"])
    rows, seen = [], set()
    for item in child["measurements"]:
        try:
            wire = item["measurement"]
            key = wire["case_sha256"], wire["leaf"]["id"]
            ensure(key not in seen and key in leaves, "duplicate or unplanned measurement leaf")
            seen.add(key)
            rows.append(
                score_measurement(
                    item, envelope, job, admitted[key[0]], leaves[key], banned, bounds
                )
            )
        except TimeoutError:
            raise
        except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
            rows.append({"state": "failed", "reason": str(exc), "disposition": "quarantined"})
    rows.extend(
        {
            "case_sha256": case,
            "leaf_id": leaf,
            "state": "unrun",
            "reason": "timed leaf result absent",
        }
        for case, leaf in sorted(leaves.keys() - seen)
    )
    state = (
        "failed"
        if any(item["state"] == "failed" for item in rows)
        else "unrun"
        if pending(rows)
        else "verified"
    )
    return state, {"leaf_rows": rows}


def freeze_r3(root: Path, spec: dict, ref: dict, cell: dict) -> tuple[dict, dict, dict]:
    original = sealed_path(root, spec["inputs"])
    plan = requests(original, cell)
    freeze_path = sealed_path(root, spec["prediction_freeze"])
    freeze = read(freeze_path)
    ensure(
        freeze["schema"] == "mindie-l4-r3-freeze/1"
        and freeze["input_sha256"] == sha(original)
        and freeze["wheel_sha256"] == ref["wheel_sha256"]
        and freeze["candidate_commit"] == ref["candidate_commit"],
        "R3 predictions are not bound to the sealed candidate and timing-free input",
    )
    for name in ("predictor", "fit", "rubric"):
        sealed_path(root, freeze[name])
    training = read(sealed_path(root, freeze["training_inventory"]))
    ensure(
        training["acquisition_sha256"] and training["input_shape_sha256"],
        "R3 training identity inventory absent",
    )
    for item in plan["requests"]:
        acquisition = digest([plan["checkpoint_sha256"], item["prompt_token_ids"], item["seed"]])
        shape = digest(
            [
                plan["checkpoint_sha256"],
                cell["prompt_tokens"],
                cell["output_tokens"],
                cell["traffic"],
            ]
        )
        ensure(
            acquisition not in training["acquisition_sha256"]
            and shape not in training["input_shape_sha256"],
            "held-out R3 acquisition or source geometry exposed to fitting",
        )
    prediction = read(sealed_path(root, freeze["prediction"]))
    ensure(
        prediction["cell_id"] == cell["id"]
        and prediction["input_sha256"] == freeze["input_sha256"],
        "frozen serving predictions differ from the requested cell",
    )
    release = read(sealed_path(root, spec["custody_release"]))
    ensure(
        release["schema"] == "mindie-l4-r3-release/1"
        and release["freeze_sha256"] == sha(freeze_path)
        and release["cell_id"] == cell["id"]
        and release["prediction_workers_exposed"] is False
        and datetime.fromisoformat(release["opened_utc"])
        > datetime.fromisoformat(freeze["frozen_utc"]),
        "R3 custodian release does not follow prediction freeze",
    )
    return plan, prediction, release | {"rubric": read(sealed_path(root, freeze["rubric"]))}


def token_metrics(requests_out: list[dict], expected: list[dict]) -> dict:
    ensure(
        [row["id"] for row in requests_out] == [row["id"] for row in expected],
        "R3 request identities changed",
    )
    ttft, tpot, starts, ends = [], [], [], []
    count = 0
    for result, spec in zip(requests_out, expected, strict=True):
        tokens = result["tokens"]
        ensure(
            result["status"] == "completed"
            and len(tokens) == spec["output_tokens"]
            and len(tokens) > 1,
            "incomplete R3 useful token stream",
        )
        times = [token["seen_ns"] for token in tokens]
        ensure(
            all(type(token["id"]) is int and token["id"] >= 0 for token in tokens)
            and all(type(ns) is int and ns > 0 for ns in times)
            and all(left < right for left, right in zip(times[:-1], times[1:], strict=True)),
            "R3 token ID or monotonic timestamp absent",
        )
        began = result["client_start_ns"]
        ensure(type(began) is int and began > 0, "R3 client clock origin missing")
        ttft.append(times[0] / 1e6)
        tpot.append((times[-1] - times[0]) / (len(times) - 1) / 1e6)
        starts.append(began)
        ends.append(began + times[-1])
        count += len(tokens)
    return {
        "ttft_p50_ms": statistics.median(ttft),
        "ttft_p90_ms": quantile(ttft, 0.9),
        "tpot_p50_ms": statistics.median(tpot),
        "tpot_p90_ms": quantile(tpot, 0.9),
        "throughput_tokens_s": count * 1e9 / (max(ends) - min(starts)),
    }


def check_r3_topology(
    job: Path, root: Path, release: dict, prediction: dict, envelope: dict
) -> None:
    joined = read(sealed_path(root, release["trace_join"]))
    ensure(
        joined["schema"] == "mindie-l4-occurrence-join/1" and joined["occurrences"],
        "R3 trace topology missing",
    )
    ensure(
        joined["acquisition_sha256"] == envelope["child"]["sha256"],
        "trace join differs from sealed acquisition",
    )
    raw = {ref["sha256"] for ref in joined["raw_traces"] if sealed_path(job, ref).is_file()}
    expected = prediction["occurrence_topology"]
    observed, tasks = {}, set()
    for event in joined["occurrences"]:
        task = tuple(
            event[field] for field in ("iteration", "rank", "stream", "graph_replay", "task_id")
        )
        key = event["occurrence_id"]
        ensure(
            task not in tasks and key not in observed and event["raw_sha256"] in raw,
            "R3 task/occurrence join is ambiguous or lacks a raw trace",
        )
        ensure(0 <= event["rank"] < len(envelope["fence"]["rank_to_phy"]), "invalid observed rank")
        tasks.add(task)
        observed[key] = {
            field: event[field]
            for field in ("rank", "stream", "abi", "inputs", "outputs", "dependencies")
        }
        bound = prediction["physical_bounds"][key]
        ensure(
            event["boundary_id"] == bound["boundary_id"],
            "R3 bound crosses the observed physical cut",
        )
        compare_bound(bound["lower_ns"], event["measured_ns"], bound["clock_tolerance_ns"])
    ensure(
        observed == expected, "R3 binding, topology or stream order differs from frozen prediction"
    )


def score_r3(
    job: Path, root: Path, envelope: dict, child: dict, frozen: tuple[dict, dict, dict]
) -> tuple[str, dict]:
    plan, prediction, release = frozen
    ensure(
        child["schema"] == "mindie-l4-r3-acquisition/1"
        and child["status"] == "completed"
        and child["input_sha256"] == prediction["input_sha256"]
        and envelope["child"]["sha256"] == release["acquisition_sha256"],
        "R3 raw acquisition is outside the release",
    )
    for stamp in ("start", "stop"):
        ensure(
            sha(job / f"capture-{stamp}.json") == child[f"capture_{stamp}_sha256"],
            "capture toggle receipt changed",
        )
    check_r3_topology(job, root, release, prediction, envelope)
    observed = token_metrics(child["requests"], plan["requests"])
    token_metrics(child["profiled_requests"], plan["requests"])
    metrics = {}
    for key, actual in observed.items():
        simulated, threshold = prediction["metrics"][key], release["rubric"][key]
        ensure(
            type(simulated) in (float, int) and math.isfinite(simulated) and simulated > 0,
            "missing positive candidate serving estimate",
        )
        limit = 0.15 if "p90" in key else 0.10
        ensure(
            type(threshold) in (float, int) and 0 < threshold <= limit,
            "R3 rubric exceeds frozen threshold",
        )
        error = (simulated - actual) / actual
        metrics[key] = {
            "observed": actual,
            "predicted": simulated,
            "relative_error": error,
            "limit": threshold,
            "state": "verified" if abs(error) <= threshold else "failed",
        }
    return ("failed" if pending(list(metrics.values())) else "verified"), {"metrics": metrics}


def score_cell(args: argparse.Namespace, ref: dict, cell: dict, row: Placement) -> dict:
    root = args.reference.parent
    result = {"cell_id": row.cell, "wave": row.wave, "sku_family": row.family}
    try:
        spec = ref["cells"].get(row.cell)
        if spec is None:
            raise Unavailable("no custodian specification for this matrix cell")
        # Open neither the R3 job nor any measured artifact until custody has been checked.
        frozen = freeze_r3(root, spec, ref, cell) if row.wave == "R3" else None
        envelope, child_path, child = read_child(args.receipt_root, row, ref)
        if frozen is None:
            state, evidence = score_bench(root, spec, envelope, child, child_path.parent)
        else:
            state, evidence = score_r3(child_path.parent, root, envelope, child, frozen)
        return result | {"state": state, **evidence}
    except (Unavailable, FileNotFoundError, TimeoutError, ImportError) as exc:
        return result | {"state": "unrun", "reason": type(exc).__name__}
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError) as exc:
        return result | {"state": "failed", "reason": str(exc)}


def score(args: argparse.Namespace) -> int:
    ref = reference(args.reference)
    path = sealed_path(args.reference.parent, ref["matrix"])
    doc, placements = matrix(path)
    deadline = time.monotonic() + doc["budgets"]["score_seconds"]
    rows = []
    for cell in doc["cells"]:
        row = placements[cell["id"]]
        if not args.include_deferred and doc["hosts"][row.host].get("priority") == "deferred":
            rows.append({"cell_id": row.cell, "state": "deferred"})
            continue
        if time.monotonic() > deadline:
            rows.append(
                {"cell_id": row.cell, "state": "unrun", "reason": "score wall budget exhausted"}
            )
            continue
        rows.append(score_cell(args, ref, cell, row))
    required = [row for row in rows if row["state"] != "deferred"]
    verdict = "fail" if not required or pending(required) else "pass"
    write(
        args.out,
        {
            "schema": "mindie-l4-live-score/1",
            "verdict": verdict,
            "candidate_commit": ref["candidate_commit"],
            "wheel_sha256": ref["wheel_sha256"],
            "reference_sha256": sha(args.reference),
            "rows": rows,
        },
    )
    return int(verdict != "pass")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for name, execute in (("preflight", preflight), ("run", run), ("score", score)):
        sub = subs.add_parser(name)
        sub.set_defaults(execute=execute)
        sub.add_argument("--out", required=True, type=Path)
        if name != "score":
            sub.add_argument("--matrix", required=True, type=Path)
            sub.add_argument("--sku-family", required=True, choices=FAMILIES)
        sub.add_argument("--reference", required=name != "preflight", type=Path)
        if name != "score":
            sub.add_argument("--lease", required=name == "run", type=Path)
            sub.add_argument(
                "--cell", action="append", help="restrict execution to covered matrix cells"
            )
        if name == "run":
            sub.add_argument("--wheel", required=True, type=Path)
        if name == "score":
            sub.add_argument("--receipt-root", required=True, type=Path)
            sub.add_argument("--include-deferred", action="store_true", help="also require A2")
    truth = subs.add_parser("hardware-truth", help="verify the immutable CPU-side evidence index")
    truth.set_defaults(execute=hardware_truth)
    truth.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    truth.add_argument("--data-root", type=Path, help="override the matrix archive root")
    truth.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if (REPO / "mindie_agent").is_dir():
        sys.path.insert(0, str(REPO))
    sys.dont_write_bytecode = True
    from mindie_agent.core.outcome import MindieCoreError

    try:
        return args.execute(args)
    except (
        MindieCoreError,
        Unavailable,
        TimeoutError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        print(
            f"live_verify {args.mode} failed ({type(exc).__name__})"
            + (f": {exc}" if args.mode == "hardware-truth" else ""),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
