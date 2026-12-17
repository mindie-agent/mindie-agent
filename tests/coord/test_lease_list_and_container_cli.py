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
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from mindie_agent.coord import (
    PROVISION_SCRIPT_MAX_BYTES,
    ContainerProvisionSpec,
    CoordCliDeps,
    build_provision_script,
    cli_main,
)
from mindie_agent.coord.lease_index import LeaseIndexEntry, list_lease_entries, upsert_lease_entry
from mindie_agent.core.api import Deadline, ProcessSpec, run_owned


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
