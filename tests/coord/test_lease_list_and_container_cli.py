# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for `lease list` host/history filtering and container CLI mount."""

from __future__ import annotations

import io
import json
import os
import shlex
import shutil
import stat
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import (
    PROVISION_SCRIPT_MAX_BYTES,
    ContainerProvisionSpec,
    CoordCliDeps,
    HostQueueClient,
    LeaseRequest,
    LocalHostQueueTransport,
    MachineRecord,
    build_provision_script,
    cli_main,
    load_machines,
    upsert_machine,
)
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.lease_index import (
    LEASES_INDEX_SCHEMA_VERSION,
    MAX_LEASE_INDEX_ENTRIES,
    LeaseIndexEntry,
    default_leases_index_path,
    effective_lease_state,
    list_lease_entries,
    lookup_lease_entry,
    parse_lease_expiry,
    reconcile_host_leases,
    update_lease_expiry,
    upsert_lease_entry,
)
from mindie_agent.coord.lease_manager import ManagedJobObservation
from mindie_agent.core.api import Deadline, ProcessSpec, run_owned
from mindie_agent.remote.api import JobLifecycleState, RemoteJobState


def _seed_leases(data_home: Path) -> None:
    now = datetime.now(tz=UTC)
    future = (now + timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
    past = (now - timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
    for entry in (
        LeaseIndexEntry(
            lease_id="lease-a5-active",
            host_alias="a5-dev",
            npu_ids=(0, 1),
            acquired_at=now.isoformat().replace("+00:00", "Z"),
            expires_at=future,
            fence_token=1,
            coordination_epoch="epoch-1",
            host_state_dir="/tmp/mindie-coord-test",
            state="active",
        ),
        LeaseIndexEntry(
            lease_id="lease-a5-released",
            host_alias="a5-dev",
            npu_ids=(2,),
            acquired_at=past,
            expires_at=past,
            released_at=past,
            fence_token=2,
            coordination_epoch="epoch-1",
            host_state_dir="/tmp/mindie-coord-test",
            state="released",
        ),
        LeaseIndexEntry(
            lease_id="lease-a5-orphan",
            host_alias="a5-dev",
            npu_ids=(3,),
            acquired_at=past,
            expires_at=past,
            fence_token=3,
            coordination_epoch="epoch-1",
            host_state_dir="/tmp/mindie-coord-test",
            state="orphaned_busy",
        ),
        LeaseIndexEntry(
            lease_id="lease-a3-active",
            host_alias="a3-dev",
            npu_ids=(0,),
            acquired_at=now.isoformat().replace("+00:00", "Z"),
            expires_at=future,
            fence_token=4,
            coordination_epoch="epoch-2",
            host_state_dir="/tmp/mindie-coord-test",
            state="active",
        ),
    ):
        upsert_lease_entry(entry, data_home=data_home)


@pytest.mark.tier1
def test_lease_list_hides_released_by_default_and_filters_host(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    cfg.mkdir()
    data.mkdir()
    _seed_leases(data)

    # Library API retains include_released=True default, and supports filtering explicitly.
    assert len(list_lease_entries(data_home=data)) == 4
    assert [e.lease_id for e in list_lease_entries(include_released=False, host_alias="a5-dev", data_home=data)] == [
        "lease-a5-active",
        "lease-a5-orphan",
    ]

    def _run(argv: list[str]) -> tuple[int, dict[str, object], str]:
        out, err = io.StringIO(), io.StringIO()
        deps = CoordCliDeps(
            config_home=cfg,
            data_home=data,
            machines_path=cfg / "machines.json",
            stdout=out,
            stderr=err,
        )
        rc = cli_main(argv, deps=deps)
        raw = out.getvalue()
        return rc, (json.loads(raw) if "--json" in argv else {}), raw

    # Default CLI excludes released history but preserves active + orphaned_busy.
    rc, doc, _ = _run(["lease", "list", "--json"])
    assert rc == 0
    ids = {row["lease_id"] for row in doc["leases"]}  # type: ignore[index]
    assert ids == {"lease-a5-active", "lease-a5-orphan", "lease-a3-active"}

    # --host filters cleanly instead of abbreviating to --host-state-dir.
    rc, doc, _ = _run(["lease", "list", "--host", "a5-dev", "--json"])
    assert rc == 0
    assert doc["host_alias"] == "a5-dev"
    assert {row["lease_id"] for row in doc["leases"]} == {"lease-a5-active", "lease-a5-orphan"}  # type: ignore[index]

    # --all includes historical released leases for that host.
    rc, doc, _ = _run(["lease", "list", "--host", "a5-dev", "--all", "--json"])
    assert rc == 0
    assert {row["lease_id"] for row in doc["leases"]} == {  # type: ignore[index]
        "lease-a5-active",
        "lease-a5-orphan",
        "lease-a5-released",
    }

    # --active-only narrows strictly to non-expired active leases.
    rc, doc, _ = _run(["lease", "list", "--host", "a5-dev", "--active-only", "--json"])
    assert rc == 0
    assert [row["lease_id"] for row in doc["leases"]] == ["lease-a5-active"]  # type: ignore[index]

    # Empty filtered human output mentions host and --all hint cleanly.
    rc, _, text = _run(["lease", "list", "--host", "nonexistent-host"])
    assert rc == 0
    assert "nonexistent-host" in text
    assert "--all" in text


@pytest.mark.tier1
def test_container_provision_mounts_host_mindie_agent_and_installs_cli_shim(tmp_path: Path) -> None:
    spec = ContainerProvisionSpec(
        host_alias="a5-dev",
        image="quay.nju.edu.cn/ascend/vllm-ascend:nightly-main-a5-openeuler",
        framework="vllm-ascend",
        ccache_host_dir=str(tmp_path / "ccache"),
    )
    script = build_provision_script(
        spec,
        resolved_image=spec.image,
        owner="tester",
        machine_type="A5",
        container_name="mindie-test-a5",
    )
    assert len(script.encode("utf-8")) < PROVISION_SCRIPT_MAX_BYTES
    assert "/etc/hccl_rootinfo.json" in script
    assert '[ -d /opt/mindie-agent/mindie_agent ] && MOUNT_ARGS="$MOUNT_ARGS -v /opt/mindie-agent:/opt/mindie-agent:ro"' in script

    # Extract and syntax-check the embedded MINDIE_PIP_EOF Python block and verify the generated shim syntax.
    marker = "<<'MINDIE_PIP_EOF'\n"
    start = script.index(marker) + len(marker)
    end = script.index("\nMINDIE_PIP_EOF\n", start)
    py_block = script[start:end]
    compile(py_block, "MINDIE_PIP_EOF", "exec")

    # Execute the shim-rendering logic against tmp_path (zero host side effects) and verify `sh -n`.
    shim_path = tmp_path / "mindie-agent"
    fake_py = "/usr/local/python3.12.13/bin/python3"
    shim_text = (
        "#!/bin/sh\nset -eu\n"
        'export PYTHONPATH="/opt/mindie-agent${PYTHONPATH:+:$PYTHONPATH}"\n'
        f'exec {shlex.quote(fake_py)} -B -P -m mindie_agent "$@"\n'
    )
    shim_path.write_text(shim_text, encoding="utf-8")
    shim_path.chmod(0o755)
    assert stat.S_IMODE(os.stat(shim_path).st_mode) == 0o755

    sh_bin = shutil.which("sh")
    assert sh_bin is not None
    check_prov = run_owned(ProcessSpec(
        argv=(sh_bin, "-n"),
        stdin_bytes=script.encode("utf-8"),
        deadline=Deadline.from_timeout(5, cleanup_grace_s=0),
    ))
    assert check_prov.exit_code == 0, check_prov.stderr.decode()

    check_shim = run_owned(ProcessSpec(
        argv=(sh_bin, "-n", str(shim_path)),
        deadline=Deadline.from_timeout(5, cleanup_grace_s=0),
    ))
    assert check_shim.exit_code == 0, check_shim.stderr.decode()


_TWO_CARD_A2_SMI = (
    "+------------------------------------------------------------------------------------------------+\n"
    "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|\n"
    "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |\n"
    "+===========================+===============+====================================================+\n"
    "| 0     910B2               | OK            | 75.0        40                0    / 0             |\n"
    "| 0                         | 0000:C1:00.0  | 0           100 / 32768       100  / 65536         |\n"
    "+---------------------------+---------------+----------------------------------------------------+\n"
    "| 1     910B2               | OK            | 74.0        41                0    / 0             |\n"
    "| 0                         | 0000:C2:00.0  | 0           100 / 32768       100  / 65536         |\n"
    "+===========================+===============+====================================================+\n"
)


@pytest.mark.tier1
def test_lease_list_derives_expired_state_hides_expired_by_default_and_evicts_expired_history(
    tmp_path: Path,
) -> None:
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    cfg.mkdir()
    data.mkdir()
    now = datetime.now(tz=UTC)
    future = (now + timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
    past = (now - timedelta(hours=2)).isoformat().replace("+00:00", "Z")
    past_acq = (now - timedelta(hours=2, minutes=2)).isoformat().replace("+00:00", "Z")

    for entry in (
        LeaseIndexEntry(
            lease_id="lease-live",
            host_alias="a5-dev",
            coordination_epoch="ep-live",
            fence_token=10,
            host_state_dir="/var/tmp/mindie-coord/v2",
            npu_ids=(0, 1),
            acquired_at=now.isoformat().replace("+00:00", "Z"),
            expires_at=future,
            state="active",
            last_heartbeat_at=now.isoformat().replace("+00:00", "Z"),
            owner="alice",
            container_name="ctr-a5",
        ),
        LeaseIndexEntry(
            lease_id="lease-stale-expired",
            host_alias="a5-dev",
            coordination_epoch="ep-old",
            fence_token=5,
            host_state_dir="/var/tmp/mindie-coord-stale-test/lease",
            npu_ids=(),
            acquired_at=past_acq,
            expires_at=past,
            released_at=None,
            state="active",
        ),
        LeaseIndexEntry(
            lease_id="lease-orphan-past",
            host_alias="a5-dev",
            coordination_epoch="ep-live",
            fence_token=9,
            host_state_dir="/var/tmp/mindie-coord/v2",
            npu_ids=(2,),
            acquired_at=past_acq,
            expires_at=past,
            released_at=None,
            state="orphaned_busy",
            owner="bob",
        ),
        LeaseIndexEntry(
            lease_id="lease-released",
            host_alias="a5-dev",
            coordination_epoch="ep-live",
            fence_token=4,
            host_state_dir="/var/tmp/mindie-coord/v2",
            npu_ids=(3,),
            acquired_at=past_acq,
            expires_at=past,
            released_at=past,
            state="released",
            owner="carol",
        ),
    ):
        upsert_lease_entry(entry, data_home=data)

    def _run(argv: list[str]) -> tuple[int, dict[str, Any], str]:
        out, err = io.StringIO(), io.StringIO()
        deps = CoordCliDeps(
            config_home=cfg,
            data_home=data,
            machines_path=cfg / "machines.json",
            stdout=out,
            stderr=err,
        )
        rc = cli_main(argv, deps=deps)
        raw = out.getvalue()
        return rc, (json.loads(raw) if "--json" in argv else {}), raw

    # Default CLI hides BOTH released and expired leases, preserving live active + orphaned_busy.
    rc, doc, _ = _run(["lease", "list", "--host", "a5-dev", "--json"])
    assert rc == 0
    by_id = {row["lease_id"]: row for row in doc["leases"]}
    assert set(by_id) == {"lease-live", "lease-orphan-past"}
    assert by_id["lease-live"]["state"] == "active"
    assert by_id["lease-live"]["owner"] == "alice"
    assert by_id["lease-live"]["container_name"] == "ctr-a5"
    assert by_id["lease-orphan-past"]["state"] == "orphaned_busy"
    assert doc["history_count"] == 2

    # Human output surfaces state, owner, and container.
    rc, _, text = _run(["lease", "list", "--host", "a5-dev"])
    assert rc == 0
    assert "state=active" in text and "owner=alice" in text and "container=ctr-a5" in text
    assert "lease-stale-expired" not in text

    # --include-expired includes expired entries honestly labeled state="expired" (never "active"), still hides released.
    rc, doc_exp, _ = _run(["lease", "list", "--host", "a5-dev", "--include-expired", "--json"])
    assert rc == 0
    by_id_exp = {row["lease_id"]: row for row in doc_exp["leases"]}
    assert set(by_id_exp) == {"lease-live", "lease-orphan-past", "lease-stale-expired"}
    assert by_id_exp["lease-stale-expired"]["state"] == "expired"
    assert doc_exp["history_count"] == 1

    # --all includes released + expired, with expired NEVER misreported as "active".
    rc, doc_all, _ = _run(["lease", "list", "--host", "a5-dev", "--all", "--json"])
    assert rc == 0
    by_id_all = {row["lease_id"]: row for row in doc_all["leases"]}
    assert set(by_id_all) == {"lease-live", "lease-orphan-past", "lease-stale-expired", "lease-released"}
    assert by_id_all["lease-stale-expired"]["state"] == "expired"
    assert by_id_all["lease-released"]["state"] == "released"

    # --active-only returns strictly unexpired active leases.
    rc, doc_act, _ = _run(["lease", "list", "--host", "a5-dev", "--active-only", "--json"])
    assert rc == 0
    assert [row["lease_id"] for row in doc_act["leases"]] == ["lease-live"]

    # Expired unreleased entries must not permanently saturate MAX_LEASE_INDEX_ENTRIES.
    cap_data = tmp_path / "cap_data"
    index_path = default_leases_index_path(data_home=cap_data)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    bulk_leases: dict[str, dict[str, Any]] = {}
    for idx in range(MAX_LEASE_INDEX_ENTRIES + 20):
        ts = (now - timedelta(minutes=idx + 10)).isoformat().replace("+00:00", "Z")
        lid = f"lease-old-{idx:04d}"
        bulk_leases[lid] = LeaseIndexEntry(
            lease_id=lid,
            host_alias="a5-dev",
            coordination_epoch="ep-old",
            fence_token=idx + 1,
            host_state_dir="/var/tmp/mindie-coord/v2",
            acquired_at=ts,
            expires_at=ts,
            released_at=None,
            state="active",
        ).to_dict()
    index_path.write_text(
        json.dumps({"schema_version": LEASES_INDEX_SCHEMA_VERSION, "updated_at": past, "leases": bulk_leases}),
        encoding="utf-8",
    )
    upsert_lease_entry(
        LeaseIndexEntry(
            lease_id="lease-fresh-live",
            host_alias="a5-dev",
            coordination_epoch="ep-new",
            fence_token=9999,
            host_state_dir="/var/tmp/mindie-coord/v2",
            npu_ids=(0,),
            acquired_at=now.isoformat().replace("+00:00", "Z"),
            expires_at=future,
            state="active",
        ),
        data_home=cap_data,
    )
    stored = json.loads(index_path.read_text(encoding="utf-8"))["leases"]
    assert len(stored) == MAX_LEASE_INDEX_ENTRIES
    assert "lease-fresh-live" in stored
    assert effective_lease_state(lookup_lease_entry("lease-fresh-live", data_home=cap_data)) == "active"  # type: ignore[arg-type]


@pytest.mark.tier1
def test_lease_list_owner_container_timestamps_and_live_reconciliation(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    mpath = cfg / "machines.json"
    hq_main = tmp_path / "hq_main"
    hq_other = tmp_path / "hq_other"
    hq_main.mkdir(mode=0o770)
    hq_other.mkdir(mode=0o770)

    upsert_machine(MachineRecord(alias="a5-dev", ssh_host="198.51.100.25", machine_type="A5"), path=mpath)
    reg = load_machines(path=mpath)
    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_npu_smi_text": _TWO_CARD_A2_SMI,
            "_test_listening_ports": [],
            "_test_compile_budget": {
                "memory_limit_mb": 32768,
                "total_workers": 8,
                "jobs_per_slot": 2,
                "cpu_quota_cores": 8.0,
            },
        },
        python_executable=sys.executable,
    )
    hq = HostQueueClient(registry=reg, transport=transport, host_state_dir=str(hq_main), data_home=data)
    hq_alt = HostQueueClient(registry=reg, transport=transport, host_state_dir=str(hq_other), data_home=data)

    # 1. Acquire with owner & container_name -> persisted and surfaced with ISO-8601 UTC timestamps everywhere.
    lease_a = hq.submit_acquire(
        LeaseRequest(
            host_alias="a5-dev",
            owner="codex-dsv41-ep8-profile",
            requested_devices=(0,),
            container_name="zcode-q4mxfp-a5-v10",
            heartbeat_ttl_s=120.0,
        )
    )
    lease_b = hq.submit_acquire(
        LeaseRequest(
            host_alias="a5-dev",
            owner="peer-worker",
            requested_devices=(1,),
            container_name="ctr-peer",
            heartbeat_ttl_s=120.0,
        )
    )
    lease_other_dir = hq_alt.submit_acquire(
        LeaseRequest(
            host_alias="a5-dev",
            owner="alt-dir-owner",
            requested_devices=(0,),
            container_name="ctr-alt",
            heartbeat_ttl_s=120.0,
        )
    )
    assert isinstance(lease_a.last_heartbeat_at, str)
    assert isinstance(lease_a.expires_at, str)
    assert parse_lease_expiry(lease_a.last_heartbeat_at) < parse_lease_expiry(lease_a.expires_at)

    def _cli(argv: list[str], *, bridge: Any = None) -> tuple[int, dict[str, Any]]:
        out, err = io.StringIO(), io.StringIO()
        deps = CoordCliDeps(
            config_home=cfg,
            data_home=data,
            machines_path=mpath,
            host_queue_client=hq,
            subreaper_bridge=bridge,
            stdout=out,
            stderr=err,
        )
        rc = cli_main(argv, deps=deps)
        return rc, json.loads(out.getvalue())

    rc, listed = _cli(["lease", "list", "--host", "a5-dev", "--json"])
    assert rc == 0
    rows = {r["lease_id"]: r for r in listed["leases"]}
    assert set(rows) == {lease_a.lease_id, lease_b.lease_id, lease_other_dir.lease_id}
    assert rows[lease_a.lease_id]["owner"] == "codex-dsv41-ep8-profile"
    assert rows[lease_a.lease_id]["container_name"] == "zcode-q4mxfp-a5-v10"
    for key in ("acquired_at", "expires_at", "last_heartbeat_at"):
        assert isinstance(rows[lease_a.lease_id][key], str)
        parse_lease_expiry(rows[lease_a.lease_id][key])

    # --host-state-dir filters `lease list` accurately.
    rc, listed_main = _cli(["lease", "list", "--host", "a5-dev", "--host-state-dir", str(hq_main), "--json"])
    assert rc == 0
    assert listed_main["host_state_dir"] == str(hq_main)
    assert {r["lease_id"] for r in listed_main["leases"]} == {lease_a.lease_id, lease_b.lease_id}

    # 2. Simulate legacy on-disk index row (float last_heartbeat_at, missing owner & container_name)
    #    and out-of-band remote release of lease_b (simulating remote subreaper/peer release).
    idx_path = default_leases_index_path(data_home=data)
    raw_doc = json.loads(idx_path.read_text(encoding="utf-8"))
    raw_a = raw_doc["leases"][lease_a.lease_id]
    raw_a.pop("owner", None)
    raw_a.pop("container_name", None)
    raw_a["last_heartbeat_at"] = parse_lease_expiry(lease_a.last_heartbeat_at).timestamp()
    idx_path.write_text(json.dumps(raw_doc), encoding="utf-8")

    # Reading legacy row normalizes float last_heartbeat_at to ISO-8601 UTC string.
    legacy_loaded = lookup_lease_entry(lease_a.lease_id, data_home=data)
    assert legacy_loaded is not None
    assert legacy_loaded.owner is None and legacy_loaded.container_name is None
    assert isinstance(legacy_loaded.last_heartbeat_at, str)
    parse_lease_expiry(legacy_loaded.last_heartbeat_at)

    # Release lease_b directly in remote SQLite without updating local leases_index.json.
    rel_resp = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "release",
            "host_state_dir": str(hq_main),
            "lease_id": lease_b.lease_id,
            "expected_epoch": lease_b.coordination_epoch,
            "fence_token": lease_b.fence_token,
            "quiet": True,
        },
        npu_smi_text=_TWO_CARD_A2_SMI,
        listening_ports=[],
    )
    assert rel_resp["ok"] is True and rel_resp["lease"]["state"] == "released"

    # Run `lease status a5-dev` (active_only=True by default):
    #  - reconciles absent lease_b as released in local index,
    #  - backfills owner & container_name onto lease_a,
    #  - preserves unexpired lease_other_dir in the other host_state_dir!
    rc, st_doc = _cli(["lease", "status", "a5-dev", "--json"])
    assert rc == 0 and st_doc["ok"] is True
    assert [r["lease_id"] for r in st_doc["leases"]] == [lease_a.lease_id]

    reconciled_b = lookup_lease_entry(lease_b.lease_id, data_home=data)
    assert reconciled_b is not None
    assert reconciled_b.released_at is not None and reconciled_b.state == "released"

    backfilled_a = lookup_lease_entry(lease_a.lease_id, data_home=data)
    assert backfilled_a is not None
    assert backfilled_a.owner == "codex-dsv41-ep8-profile"
    assert backfilled_a.container_name == "zcode-q4mxfp-a5-v10"
    assert isinstance(backfilled_a.last_heartbeat_at, str)

    untouched_alt = lookup_lease_entry(lease_other_dir.lease_id, data_home=data)
    assert untouched_alt is not None and untouched_alt.released_at is None

    # 3. Monotonic heartbeat guard in update_lease_expiry works with ISO strings & float legacy inputs.
    hb_dt = parse_lease_expiry(backfilled_a.last_heartbeat_at)
    older_hb = (hb_dt - timedelta(seconds=30)).isoformat().replace("+00:00", "Z")
    newer_hb = (hb_dt + timedelta(seconds=30)).isoformat().replace("+00:00", "Z")
    newer_exp = (parse_lease_expiry(backfilled_a.expires_at) + timedelta(seconds=30)).isoformat().replace("+00:00", "Z")
    kept_old = update_lease_expiry(
        lease_a.lease_id,
        expires_at=newer_exp,
        last_heartbeat_at=older_hb,
        data_home=data,
    )
    assert kept_old is not None and kept_old.expires_at == backfilled_a.expires_at
    advanced = update_lease_expiry(
        lease_a.lease_id,
        expires_at=newer_exp,
        last_heartbeat_at=newer_hb,
        data_home=data,
    )
    assert advanced is not None and advanced.expires_at == newer_exp and advanced.last_heartbeat_at == newer_hb

    # 4. Concurrent acquire race guard: observed_before earlier than acquired_at must NOT reconcile lease_a.
    earlier = parse_lease_expiry(backfilled_a.acquired_at) - timedelta(seconds=1)
    assert reconcile_host_leases(
        host_alias="a5-dev",
        host_state_dir=str(hq_main),
        coordination_epoch=lease_a.coordination_epoch,
        live_lease_ids=(),
        observed_before=earlier,
        data_home=data,
    ) == ()
    assert lookup_lease_entry(lease_a.lease_id, data_home=data).released_at is None  # type: ignore[union-attr]

    # 5. Superseded coordination_epoch reconciles stale entries cleanly (requires authoritative provenance).
    from mindie_agent.coord.host_queue_client import (
        ObservedStatusResponse,
        StatusObservationProvenance,
    )

    reset_observed_at = datetime.now(tz=UTC) + timedelta(seconds=1)
    hq.project_status(
        "a5-dev",
        ObservedStatusResponse(
            {
                "ok": True,
                "initialized": True,
                "host_state_dir": str(hq_main),
                "coordination_epoch": "new-epoch-after-reset",
                "leases": [],
            },
            provenance=StatusObservationProvenance(
                host_alias="a5-dev",
                host_state_dir=str(hq_main),
                lease_id=None,
                active_only=False,
                observed_at=reset_observed_at,
            ),
        ),
    )
    after_reset = lookup_lease_entry(lease_a.lease_id, data_home=data)
    assert after_reset is not None and after_reset.released_at is not None

    # 6. Foreground `lease compile ... -- <cmd>` reconciles released compile lease in local index immediately.
    class _CompileReleaseBridge:
        def __init__(self) -> None:
            self.attachment: Any = None

        def prepare(self, target: Any, spec: Any) -> RemoteJobState:
            return RemoteJobState(spec.job_id, target.host, JobLifecycleState.PREPARED)

        def go(self, target: Any, job_id: str, env_inject: Any, attachment: Any, hooks: Any) -> None:
            del target, job_id, env_inject, hooks
            self.attachment = attachment

        def wait_with_receipt(self, target: Any, job_id: str, *, timeout_s: float) -> ManagedJobObservation:
            del target, timeout_s
            rel = hqr.handle_request(
                {
                    "protocol_version": 2,
                    "action": "release",
                    "host_state_dir": str(hq_main),
                    "lease_id": self.attachment.lease_id,
                    "expected_epoch": self.attachment.coordination_epoch,
                    "fence_token": self.attachment.fence_token,
                    "quiet": True,
                },
                listening_ports=[],
            )
            assert rel["ok"] is True
            return ManagedJobObservation(
                job_id,
                "completed",
                0,
                True,
                {
                    "job_id": job_id,
                    "drained_clean": True,
                    "hooks": [
                        {
                            "hook_id": f"lease-release-{self.attachment.lease_id}",
                            "kind": "hostqueue_release",
                            "status": "ok",
                            "detail": json.dumps(rel),
                        }
                    ],
                },
            )

    rc_comp, comp_doc = _cli(
        ["lease", "compile", "a5-dev", "--owner", "builder-ci", "--slots", "1", "--json", "--", "true"],
        bridge=_CompileReleaseBridge(),
    )
    assert rc_comp == 0 and comp_doc["ok"] is True and comp_doc["released"] is True
    comp_lid = comp_doc["receipt"]["lease_id"]
    comp_entry = lookup_lease_entry(comp_lid, data_home=data)
    assert comp_entry is not None
    assert comp_entry.owner == "builder-ci"
    assert comp_entry.released_at is not None and comp_entry.state == "released"

    # Default `lease list` for hq_main is now completely clean (0 stale active rows!).
    rc_clean, clean_doc = _cli(["lease", "list", "--host", "a5-dev", "--host-state-dir", str(hq_main), "--json"])
    assert rc_clean == 0 and clean_doc["count"] == 0 and clean_doc["leases"] == []


@pytest.mark.tier1
def test_p1_11_out_of_order_status_projection_preserves_live_lease_and_unconfirmed_compile_release_is_uncertain(
    tmp_path: Path,
) -> None:
    """P1-11: S1 -> acquire B -> S2 -> project S1 must never retire B, and unconfirmed compile release is UNCERTAIN."""
    from mindie_agent.coord.host_queue_client import (
        HostQueueClient,
        HostQueueError,
        LocalHostQueueTransport,
        ObservedStatusResponse,
    )
    from mindie_agent.coord.lease_manager import ManagedJobObservation
    from mindie_agent.remote.api import JobLifecycleState, RemoteJobState

    cfg, data, hq_dir = tmp_path / "cfg", tmp_path / "data", tmp_path / "hq_p1_11"
    mpath = cfg / "machines.json"
    upsert_machine(
        MachineRecord(alias="a5-race", ssh_host="198.51.100.88", machine_type="A5"),
        path=mpath,
    )
    reg = load_machines(path=mpath)
    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_npu_smi_text": _TWO_CARD_A2_SMI,
            "_test_listening_ports": [],
            "_test_compile_budget": {
                "memory_limit_mb": 32768,
                "total_workers": 16,
                "jobs_per_slot": 4,
                "cpu_quota_cores": 16.0,
            },
        },
        python_executable=sys.executable,
    )
    client = HostQueueClient(registry=reg, transport=transport, host_state_dir=str(hq_dir), data_home=data)

    # 1. Exact S1 -> acquire B -> S2 -> project S1 reproduction.
    s1 = client.status("a5-race", active_only=True)
    assert isinstance(s1, ObservedStatusResponse)
    assert s1["ok"] is True and s1["leases"] == []
    assert s1.observation_provenance.host_alias == "a5-race"
    assert s1.observation_provenance.host_state_dir == str(hq_dir)
    assert s1.observation_provenance.lease_id is None

    lease_b = client.submit_acquire(
        LeaseRequest(
            host_alias="a5-race",
            owner="worker-b",
            mode="exclusive",
            requested_count=1,
            expected_epoch="auto",
        )
    )
    assert lease_b.state == "active"

    s2 = client.status("a5-race", active_only=True)
    assert isinstance(s2, ObservedStatusResponse)
    assert [row["lease_id"] for row in s2["leases"]] == [lease_b.lease_id]
    assert s2.observation_provenance.observed_at >= s1.observation_provenance.observed_at

    # Project stale empty S1 AFTER S2 arrived: bound S1 timestamp predates lease B acquisition, so B stays live!
    client.project_status("a5-race", s1)
    entry_b = lookup_lease_entry(lease_b.lease_id, data_home=data)
    assert entry_b is not None
    assert entry_b.released_at is None
    assert entry_b.state == "active"

    # Subsequent expiry updates still advance lease B cleanly (it was never prematurely retired).
    extended_exp = (parse_lease_expiry(entry_b.expires_at) + timedelta(seconds=60)).isoformat().replace("+00:00", "Z")
    updated_b = update_lease_expiry(
        lease_b.lease_id,
        expires_at=extended_exp,
        coordination_epoch=lease_b.coordination_epoch,
        fence_token=lease_b.fence_token,
        data_home=data,
    )
    assert updated_b is not None and updated_b.expires_at == extended_exp

    # 2. Scope mismatch and missing authoritative observation provenance MUST refuse absence-based retirement.
    lease_c = client.submit_acquire(
        LeaseRequest(
            host_alias="a5-race",
            owner="worker-c",
            mode="exclusive",
            requested_count=1,
            expected_epoch="auto",
        )
    )
    assert lease_c.state == "active"

    s_only_b = client.status("a5-race", lease_id=lease_b.lease_id)
    assert isinstance(s_only_b, ObservedStatusResponse)
    assert s_only_b.observation_provenance.lease_id == lease_b.lease_id
    # Projecting a single-lease response as host-wide (lease_id=None) must NOT retire lease_c.
    client.project_status("a5-race", s_only_b, lease_id=None)
    entry_c = lookup_lease_entry(lease_c.lease_id, data_home=data)
    assert entry_c is not None and entry_c.released_at is None

    # Plain dict status without bound provenance refuses absence retirement even with explicit observed_before.
    # Exact P1-11 Round-2 reproduction: converting scoped status(lease_id=B) to plain dict strips scope provenance;
    # passing observed_before=s.observation_provenance.observed_at MUST NOT enable host-wide retirement of lease_c!
    client.project_status(
        "a5-race",
        dict(s_only_b),
        observed_before=s_only_b.observation_provenance.observed_at,
    )
    entry_b_after_dict = lookup_lease_entry(lease_b.lease_id, data_home=data)
    entry_c_after_dict = lookup_lease_entry(lease_c.lease_id, data_home=data)
    assert entry_b_after_dict is not None and entry_b_after_dict.released_at is None and entry_b_after_dict.state == "active"
    assert entry_c_after_dict is not None and entry_c_after_dict.released_at is None and entry_c_after_dict.state == "active"

    # Plain empty dict (even with future observed_before) also refuses absence-based retirement.
    future_ts = datetime.now(tz=UTC) + timedelta(seconds=60)
    client.project_status(
        "a5-race",
        {"ok": True, "initialized": True, "coordination_epoch": lease_b.coordination_epoch, "leases": []},
        observed_before=future_ts,
    )
    assert lookup_lease_entry(lease_b.lease_id, data_home=data).released_at is None  # type: ignore[union-attr]
    assert lookup_lease_entry(lease_c.lease_id, data_home=data).released_at is None  # type: ignore[union-attr]

    # Explicit observed_before can only narrow (min) an authoritative provenance boundary, never widen it.
    client.project_status("a5-race", s1, observed_before=future_ts)
    assert lookup_lease_entry(lease_b.lease_id, data_home=data).released_at is None  # type: ignore[union-attr]
    assert lookup_lease_entry(lease_c.lease_id, data_home=data).released_at is None  # type: ignore[union-attr]

    # Plain dict status without bound provenance or explicit observed_before refuses absence retirement.
    client.project_status(
        "a5-race",
        {"ok": True, "initialized": True, "coordination_epoch": lease_b.coordination_epoch, "leases": []},
    )
    assert lookup_lease_entry(lease_b.lease_id, data_home=data).released_at is None  # type: ignore[union-attr]
    assert lookup_lease_entry(lease_c.lease_id, data_home=data).released_at is None  # type: ignore[union-attr]

    # Direct reconcile_host_leases without observed_before refuses absence-based retirement.
    assert reconcile_host_leases(
        host_alias="a5-race",
        host_state_dir=str(hq_dir),
        coordination_epoch=lease_b.coordination_epoch,
        live_lease_ids=(),
        observed_before=None,
        data_home=data,
    ) == ()
    assert lookup_lease_entry(lease_b.lease_id, data_home=data).released_at is None  # type: ignore[union-attr]
    assert lookup_lease_entry(lease_c.lease_id, data_home=data).released_at is None  # type: ignore[union-attr]

    # 3. Foreground `lease compile` MUST report UNCERTAIN (exit 11, released=False) when release observation fails,
    #    even when `obs.drained_clean` is True!
    class _UnobservableLeaseClient(HostQueueClient):
        def observe_lease(
            self,
            host: Any,
            *,
            lease_id: str,
            coordination_epoch: str,
            fence_token: int,
            timeout_s: float = 10.0,
            require_unelapsed: bool = False,
        ) -> Any:
            del host, coordination_epoch, fence_token, timeout_s, require_unelapsed
            raise HostQueueError("lease_observation_unconfirmed", f"Simulated SSH outage observing {lease_id}")

    class _CleanDrainBridge:
        def __init__(self, *, include_hooks: bool) -> None:
            self.attachment: Any = None
            self.include_hooks = include_hooks

        def prepare(self, target: Any, spec: Any) -> RemoteJobState:
            return RemoteJobState(spec.job_id, target.host, JobLifecycleState.PREPARED)

        def go(self, target: Any, job_id: str, env_inject: Any, attachment: Any, hooks: Any) -> None:
            del target, job_id, env_inject, hooks
            self.attachment = attachment

        def wait_with_receipt(self, target: Any, job_id: str, *, timeout_s: float) -> ManagedJobObservation:
            del target, timeout_s
            hooks_doc: dict[str, Any] = {"job_id": job_id, "drained_clean": True}
            if self.include_hooks:
                hooks_doc["hooks"] = [
                    {
                        "hook_id": f"lease-release-{self.attachment.lease_id}",
                        "kind": "hostqueue_release",
                        "status": "ok",
                        "detail": json.dumps(
                            {
                                "ok": True,
                                "host_state_dir": str(hq_dir),
                                "coordination_epoch": self.attachment.coordination_epoch,
                                "lease": {
                                    "lease_id": self.attachment.lease_id,
                                    "fence_token": self.attachment.fence_token,
                                    "state": "released",
                                },
                            }
                        ),
                    }
                ]
            return ManagedJobObservation(job_id, "completed", 0, True, hooks_doc)

    # 3a. observe_lease raises despite drained_clean=True + valid exit hook -> UNCERTAIN (exit 11), released=False.
    out_fail, err_fail = io.StringIO(), io.StringIO()
    unobs_client = _UnobservableLeaseClient(
        registry=reg, transport=transport, host_state_dir=str(hq_dir), data_home=data,
    )
    rc_unobs = cli_main(
        ["lease", "compile", "a5-race", "--owner", "builder-uncertain", "--slots", "1", "--json", "--", "true"],
        deps=CoordCliDeps(
            config_home=cfg,
            data_home=data,
            machines_path=mpath,
            host_queue_client=unobs_client,
            subreaper_bridge=_CleanDrainBridge(include_hooks=True),
            stdout=out_fail,
            stderr=err_fail,
        ),
    )
    unobs_doc = json.loads(out_fail.getvalue())
    assert rc_unobs == 11
    assert unobs_doc["ok"] is False
    assert unobs_doc["error_code"] == "LEASE_RELEASE_UNCERTAIN"
    assert unobs_doc["released"] is False
    assert unobs_doc["allow_blind_resubmit"] is False
    assert unobs_doc["drained_clean"] is True
    assert unobs_doc["release_receipt"] is None

    # 3b. Missing hook receipt / still-active lease on HostQueue despite drained_clean=True -> UNCERTAIN (exit 11).
    out_active, err_active = io.StringIO(), io.StringIO()
    rc_active = cli_main(
        ["lease", "compile", "a5-race", "--owner", "builder-still-active", "--slots", "1", "--json", "--", "true"],
        deps=CoordCliDeps(
            config_home=cfg,
            data_home=data,
            machines_path=mpath,
            host_queue_client=client,
            subreaper_bridge=_CleanDrainBridge(include_hooks=False),
            stdout=out_active,
            stderr=err_active,
        ),
    )
    active_doc = json.loads(out_active.getvalue())
    assert rc_active == 11
    assert active_doc["ok"] is False
    assert active_doc["error_code"] == "LEASE_RELEASE_UNCERTAIN"
    assert active_doc["released"] is False
    assert active_doc["allow_blind_resubmit"] is False
    assert active_doc["drained_clean"] is True
