# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cross-generation live patrol regression ledger (Cycle 1 `W2-PATROL-001..013` + Cycle 2 `W3-PATROL-001..004`).

[Role] Codify every confirmed P0/P1/P2 defect from Cycle 1 (`wave2-surfaces` @ `8ff9ed4d`)
and Cycle 2 (`wave3-hardened` @ `5d2af76f`) into permanent opt-in regression tests re-run
across Wave 3+ and future releases.
[Invariants]
- Auto-skipped offline unless `--run-live` or `MINDIE_LIVE_PATROL=1` (via `conftest.py`).
- Every regression test maps 1:1 to a canonical `W2-PATROL-001..013` or `W3-PATROL-001..004`
  defect in `docs/patrol-matrix.md` with cross-references to `CODEX-*` and `DSH-*` IDs.
- Zero host config mutation, zero shared `/tmp/mindie-hostqueue`, zero IP/secret printing,
  zero destructive `confirm=True` calls.
[Timeouts & Locks] All subprocess calls use explicit bounded timeouts via `patrol_runner._run_cmd`.
[Side-Effect Policy] Strictly isolated to temp directories and `/tmp/mindie-qa-*` sandboxes.
"""

from __future__ import annotations

import ast
import json
import statistics
import struct
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from .conftest import PatrolSettings


@dataclass(frozen=True, slots=True)
class RegressionEntry:
    """Immutable metadata linking a regression test to a confirmed live patrol defect."""

    defect_id: str
    severity: str
    found_in_tag: str
    source_ids: tuple[str, ...]
    host_group: str
    case_ids: tuple[str, ...]
    suspected_module: str
    summary: str


REGRESSION_LEDGER: tuple[RegressionEntry, ...] = (
    RegressionEntry(
        defect_id="W2-PATROL-001",
        severity="P0",
        found_in_tag="wave2-surfaces",
        source_ids=("CODEX-DEF-004", "DSH-DEF-002"),
        host_group="codex+dsh",
        case_ids=("M04", "M05", "M06", "M08", "M11", "S02"),
        suspected_module="mindie_agent.remote.target",
        summary="mindie-machines/2 schema mismatch (ssh_host/ssh_user/ssh_port/container.container_id vs host/user/port/container.id)",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-002",
        severity="P0",
        found_in_tag="wave2-surfaces",
        source_ids=("DSH-DEF-006",),
        host_group="dsh-dsv4.1-max",
        case_ids=("M17",),
        suspected_module="mindie_agent.install.plugins_gen",
        summary="Shipped plugins/generated/dsh/cordis.patch.yml must be a top-level YAML array for real dsh 0.2.0-rc.2",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-003",
        severity="P0",
        found_in_tag="wave2-surfaces",
        source_ids=("DSH-DEF-007",),
        host_group="dsh-dsv4.1-max",
        case_ids=("M17",),
        suspected_module="mindie_agent.install.hosts",
        summary="Shipped DSH index.mjs ESM load + @deepseek-ai/dsh-mcp-client + DshHostInstaller profile & skill mount",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-004",
        severity="P1",
        found_in_tag="wave2-surfaces",
        source_ids=("CODEX-DEF-007", "DSH-DEF-005"),
        host_group="codex+dsh",
        case_ids=("M13", "S04"),
        suspected_module="mindie_agent.check.env_check",
        summary="Remote check/dbg modules must not fail with remote_runner_unavailable (missing run_remote_python_json)",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-005",
        severity="P1",
        found_in_tag="wave2-surfaces",
        source_ids=("CODEX-DEF-003", "DSH-DEF-003"),
        host_group="codex+dsh",
        case_ids=("M02", "M09"),
        suspected_module="mindie_agent.coord.machines",
        summary="Legacy v0.1 ~/.mindie/endpoints.json migration or explicit diagnostic warning into machines.json",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-006",
        severity="P1",
        found_in_tag="wave2-surfaces",
        source_ids=("DSH-DEF-008",),
        host_group="dsh-dsv4.1-max",
        case_ids=("M17",),
        suspected_module="plugins/ssot.yaml",
        summary="plugins/ssot.yaml hosts.dsh.semver_range must accept real dsh 0.2.0-rc.2",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-007",
        severity="P2",
        found_in_tag="wave2-surfaces",
        source_ids=("CODEX-DEF-006",),
        host_group="codex-magpie-6.2-sol-xhigh-fast",
        case_ids=("M12",),
        suspected_module="mindie_agent.install.doctor",
        summary="doctor --remote must recognize valid mindie-machines/2 hosts written by host add",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-008",
        severity="P2",
        found_in_tag="wave2-surfaces",
        source_ids=("CODEX-DEF-002", "DSH-DEF-001"),
        host_group="codex+dsh",
        case_ids=("M02",),
        suspected_module="mindie_agent.knowledge.snapshot",
        summary="MINDIE_KB_FEEDS_ROOT env var must be honored by resolve_active_feeds_root() without manual kb sync",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-009",
        severity="P2",
        found_in_tag="wave2-surfaces",
        source_ids=("CODEX-DEF-005", "DSH-DEF-004"),
        host_group="codex+dsh",
        case_ids=("M10",),
        suspected_module="mindie_agent.coord.cli",
        summary="mindie-agent lease CLI must expose --host-state-dir or honor MINDIE_COORD_HOST_STATE_DIR",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-010",
        severity="P2",
        found_in_tag="wave2-surfaces",
        source_ids=("CODEX-DEF-008", "DSH-DEF-009"),
        host_group="codex+dsh",
        case_ids=("M17",),
        suspected_module="mindie_agent.install.cli",
        summary="mindie-agent install --dry-run CLI subprocess wall-clock must stay within advertised <30ms budget",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-011",
        severity="P2",
        found_in_tag="wave2-surfaces",
        source_ids=("CODEX-DEF-001",),
        host_group="codex-magpie-6.2-sol-xhigh-fast",
        case_ids=("M01",),
        suspected_module="mindie_agent.mcp.schemas",
        summary="kb_query/kb_explain descriptions must contain searchable 'KB'/'knowledge base' keywords for Codex tool_search",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-012",
        severity="P2",
        found_in_tag="wave2-surfaces",
        source_ids=("CODEX-DEF-009",),
        host_group="codex-magpie-6.2-sol-xhigh-fast",
        case_ids=("S03",),
        suspected_module="mindie_agent.mcp.schemas",
        summary="kb_query/kb_explain inputSchema must declare minimum: 256 on token_budget",
    ),
    RegressionEntry(
        defect_id="W2-PATROL-013",
        severity="P2",
        found_in_tag="wave2-surfaces",
        source_ids=("DSH-DEF-010",),
        host_group="dsh-dsv4.1-max",
        case_ids=("S03",),
        suspected_module="mindie_agent.knowledge.api",
        summary="kb_explain schema/input_repair must clearly advise intent='reference' (@REV) when condition keys are unknown",
    ),
    RegressionEntry(
        defect_id="W3-PATROL-001",
        severity="P0",
        found_in_tag="wave3-hardened",
        source_ids=("DSH-W3-DEF-001",),
        host_group="dsh-dsv4.1-max",
        case_ids=("M17", "S01", "S02", "S03", "S04", "S05", "S06"),
        suspected_module="mindie_agent.install.plugins_gen",
        summary="Shipped plugins/generated/dsh/index.mjs apply() must return undefined (void), not plain object { server, hooksCount } that crashes Cordis safeCollect()",
    ),
    RegressionEntry(
        defect_id="W3-PATROL-002",
        severity="P1",
        found_in_tag="wave3-hardened",
        source_ids=("DSH-W3-DEF-002",),
        host_group="codex+dsh",
        case_ids=("M12",),
        suspected_module="mindie_agent.install.hosts",
        summary="DshHostInstaller._verify_installed_readonly must report not_installed (not misconfigured) when stock ~/.dsh/profiles/headless/cordis.patch.yml exists without mindie-agent",
    ),
    RegressionEntry(
        defect_id="W3-PATROL-003",
        severity="P1",
        found_in_tag="wave3-hardened",
        source_ids=("CODEX-W3-DEF-001", "DSH-W3-DEF-003"),
        host_group="codex+dsh",
        case_ids=("M14",),
        suspected_module="mindie_agent.debugger.slim_moe",
        summary="build_remote_slim_moe_script() must emit self-contained pure-stdlib Python with zero mindie_agent.* imports",
    ),
    RegressionEntry(
        defect_id="W3-PATROL-004",
        severity="P2",
        found_in_tag="wave3-hardened",
        source_ids=("CODEX-W3-DEF-002", "DSH-W3-DEF-004"),
        host_group="codex+dsh",
        case_ids=("M02",),
        suspected_module="mindie_agent.mcp.adapters",
        summary="MCP kb_query(node_prefix='mindie://') must return invalid_argument/not_sent/failed/reportable=false + input_repair (not internal_error/uncertain/unknown/reportable=true)",
    ),
)


# ---------------------------------------------------------------------------
# P0 Regressions (W2-PATROL-001 .. W2-PATROL-003)
# ---------------------------------------------------------------------------


@pytest.mark.live_host
@pytest.mark.live_npu
def test_regression_w2_001_machines_v2_remote_target_schema(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W2-PATROL-001 (P0): `remote.target` resolves `mindie-machines/2` aliases written by `coord.machines`."""
    cfg = tmp_path / "cfg_w2_001"
    data = tmp_path / "data_w2_001"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "machines.json").write_text(
        json.dumps(
            {
                "schema_version": "mindie-machines/2",
                "default_alias": "patrol-a3",
                "machines": {
                    "patrol-a3": {
                        "ssh_host": "127.0.0.1",
                        "ssh_port": 2222,
                        "ssh_user": "ascend",
                        "auth_ref": "ssh-key:default",
                        "machine_type": "A3",
                        "container": {
                            "mode": "docker_exec",
                            "name": "exp_test_ctr",
                            "container_id": "deadbeef1234",
                            "image": "vllm-ascend:test",
                        },
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    env = patrol_runner._clean_subprocess_env(config_home=cfg, data_home=data)
    check_py = (
        "from mindie_agent.remote.target import resolve_target\n"
        "spec = resolve_target('patrol-a3')\n"
        "assert spec.host == '127.0.0.1', f'host={spec.host!r}'\n"
        "assert spec.port == 2222, f'port={spec.port!r}'\n"
        "assert spec.user == 'ascend', f'user={spec.user!r}'\n"
        "assert spec.container_name in ('exp_test_ctr', 'deadbeef1234') or getattr(spec, 'container', None)\n"
        "print('machines_v2_ok')\n"
    )
    rc, out, err, _ = patrol_runner._run_cmd(
        [str(patrol_env.venv_python), "-c", check_py],  # type: ignore[attr-defined]
        cwd=tmp_path,
        env=env,
        timeout_s=15.0,
    )
    assert rc == 0 and "machines_v2_ok" in out, (
        f"W2-PATROL-001 regression: remote.target failed to parse mindie-machines/2 fields: "
        f"rc={rc} err={patrol_runner.sanitize_text(err[:300])}"
    )


@pytest.mark.live_host
def test_regression_w2_002_dsh_shipped_cordis_patch_array_schema(
    patrol_runner: ModuleType,
    patrol_settings: PatrolSettings,
    patrol_env: object,
) -> None:
    """W2-PATROL-002 (P0): Shipped `plugins/generated/dsh/cordis.patch.yml` passes real `dsh --dump-config`."""
    if "dsh" not in patrol_settings.groups:
        pytest.skip("dsh group not enabled")
    shipped = Path(patrol_env.extracted_src) / "plugins" / "generated" / "dsh" / "cordis.patch.yml"  # type: ignore[attr-defined]
    if not shipped.is_file():
        pytest.skip(f"Shipped DSH patch missing at {shipped}")
    dsh_bin = patrol_runner._resolve_host_binary("dsh")
    rc, _out, err, _ = patrol_runner._run_cmd(
        [dsh_bin, "headless", "--patch", str(shipped), "--dump-config"],
        timeout_s=20.0,
    )
    assert rc == 0, (
        f"W2-PATROL-002 regression: shipped DSH cordis.patch.yml rejected by real dsh (rc={rc}): "
        f"{patrol_runner.sanitize_text(err[:400])}"
    )


@pytest.mark.live_host
def test_regression_w2_003_dsh_shipped_index_mjs_and_installer(
    patrol_runner: ModuleType,
    patrol_settings: PatrolSettings,
    patrol_env: object,
) -> None:
    """W2-PATROL-003 (P0): Shipped DSH `index.mjs` loads in Node ESM & uses real Cordis `ctx.agents` API."""
    if "dsh" not in patrol_settings.groups:
        pytest.skip("dsh group not enabled")
    index_mjs = Path(patrol_env.extracted_src) / "plugins" / "generated" / "dsh" / "index.mjs"  # type: ignore[attr-defined]
    if not index_mjs.is_file():
        pytest.skip(f"Shipped DSH index.mjs missing at {index_mjs}")
    src_text = index_mjs.read_text(encoding="utf-8")
    assert "ctx.mcp.register" not in src_text, (
        "W2-PATROL-003 regression: shipped DSH index.mjs calls nonexistent ctx.mcp.register"
    )
    assert "@deepseek-ai/dsh-mcp-client" in src_text or "mcpPluginUrl" in src_text, (
        "W2-PATROL-003 regression: shipped DSH index.mjs missing @deepseek-ai/dsh-mcp-client / mcpPluginUrl wiring"
    )
    node_bin = patrol_runner._resolve_host_binary("node")
    rc, _out, err, _ = patrol_runner._run_cmd(
        [node_bin, "--input-type=module", "-e", f"import({json.dumps(index_mjs.resolve().as_uri())})"],
        timeout_s=15.0,
    )
    assert rc == 0, (
        f"W2-PATROL-003 regression: Node ESM failed to import shipped DSH index.mjs (rc={rc}): "
        f"{patrol_runner.sanitize_text(err[:400])}"
    )


# ---------------------------------------------------------------------------
# P1 Regressions (W2-PATROL-004 .. W2-PATROL-006)
# ---------------------------------------------------------------------------


@pytest.mark.live_host
@pytest.mark.live_npu
def test_regression_w2_004_remote_check_and_dbg_transport_wired(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W2-PATROL-004 (P1): `check env`/`checkpoint` & `dbg triage`/`slim-moe` have a real remote transport."""
    group = next(iter(patrol_env.groups))  # type: ignore[attr-defined]
    ws = patrol_env.groups[group]  # type: ignore[attr-defined]
    env = patrol_runner._clean_subprocess_env(config_home=ws.config_home, data_home=ws.data_home)
    rc, out, err, _ = patrol_runner._run_cmd(
        [str(patrol_env.venv_cli), "check", "env", ws.host_alias, "--check-shm", "--json"],  # type: ignore[attr-defined]
        cwd=tmp_path,
        env=env,
        timeout_s=30.0,
    )
    combined = f"{out}\n{err}"
    assert "remote_runner_unavailable" not in combined, (
        f"W2-PATROL-004 regression: remote check env still fails with remote_runner_unavailable: {combined[:300]}"
    )
    assert rc in (0, 3), f"Unexpected rc={rc} for remote check env: {combined[:300]}"


@pytest.mark.live_host
def test_regression_w2_005_v01_endpoints_json_migration(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W2-PATROL-005 (P1): v0.1 `endpoints.json` without `machines.json` migrates or warns explicitly."""
    cfg = tmp_path / "cfg_v01"
    data = tmp_path / "data_v01"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "endpoints.json").write_text(
        json.dumps(
            {
                "default_alias": "patrol-synthetic",
                "endpoints": {
                    "patrol-synthetic": {
                        "host": "127.0.0.1",
                        "port": 22,
                        "user": "tester",
                        "cwd": "/tmp",
                        "root": "/tmp",
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    env = patrol_runner._clean_subprocess_env(config_home=cfg, data_home=data)
    rc, out, err, _ = patrol_runner._run_cmd(
        [str(patrol_env.venv_cli), "host", "list", "--json"],  # type: ignore[attr-defined]
        cwd=tmp_path,
        env=env,
        timeout_s=15.0,
    )
    combined = f"{out}\n{err}".lower()
    assert rc == 0 and ("patrol-synthetic" in combined or "endpoints.json" in combined), (
        f"W2-PATROL-005 regression: v0.1 endpoints.json silently ignored by host list: rc={rc} out={out[:240]}"
    )


@pytest.mark.live_host
def test_regression_w2_006_ssot_dsh_semver_includes_0_2_rc(
    patrol_env: object,
) -> None:
    """W2-PATROL-006 (P1): `plugins/ssot.yaml` `hosts.dsh.semver_range` accepts real `dsh 0.2.0-rc.2`."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    ssot_path = Path(patrol_env.extracted_src) / "plugins" / "ssot.yaml"  # type: ignore[attr-defined]
    ssot = yaml.safe_load(ssot_path.read_text(encoding="utf-8"))
    dsh_range = str(ssot["hosts"]["dsh"]["semver_range"])
    spec = SpecifierSet(dsh_range, prereleases=True)
    assert Version("0.2.0rc2") in spec, (
        f"W2-PATROL-006 regression: hosts.dsh.semver_range={dsh_range!r} excludes real dsh 0.2.0-rc.2"
    )


# ---------------------------------------------------------------------------
# P2 Regressions (W2-PATROL-007 .. W2-PATROL-013)
# ---------------------------------------------------------------------------


@pytest.mark.live_host
def test_regression_w2_007_doctor_remote_reads_machines_v2(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W2-PATROL-007 (P2): `doctor --remote --json` counts valid `mindie-machines/2` entries."""
    cfg = tmp_path / "cfg_doc"
    data = tmp_path / "data_doc"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "machines.json").write_text(
        json.dumps(
            {
                "schema_version": "mindie-machines/2",
                "default_alias": "doc-a3",
                "machines": {
                    "doc-a3": {
                        "ssh_host": "127.0.0.1",
                        "ssh_port": 22,
                        "ssh_user": "root",
                        "auth_ref": "ssh-key:default",
                        "machine_type": "A3",
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    env = patrol_runner._clean_subprocess_env(config_home=cfg, data_home=data)
    rc, out, err, _ = patrol_runner._run_cmd(
        [str(patrol_env.venv_cli), "doctor", "--remote", "--json", "--config-home", str(cfg), "--data-home", str(data)],  # type: ignore[attr-defined]
        cwd=tmp_path,
        env=env,
        timeout_s=20.0,
    )
    assert "0 configured remote targets" not in f"{out}\n{err}", (
        f"W2-PATROL-007 regression: doctor --remote reported 0 targets on valid machines.json (rc={rc}): {out[:300]}"
    )


@pytest.mark.live_host
def test_regression_w2_008_kb_feeds_root_env_respected(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W2-PATROL-008 (P2): `MINDIE_KB_FEEDS_ROOT` enables `kb query` without manual tarball sync."""
    corpora_root = patrol_env.corpora_root  # type: ignore[attr-defined]
    if corpora_root is None or not Path(corpora_root).is_dir():
        pytest.skip("MINDIE_PATROL_CORPORA not available")
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    env = patrol_runner._clean_subprocess_env(
        config_home=cfg,
        data_home=data,
        corpora_root=Path(corpora_root),
    )
    rc, out, err, _ = patrol_runner._run_cmd(
        [str(patrol_env.venv_cli), "kb", "query", "aclgraph", "--json"],  # type: ignore[attr-defined]
        cwd=tmp_path,
        env=env,
        timeout_s=20.0,
    )
    assert rc == 0, f"W2-PATROL-008 regression: kb query failed with MINDIE_KB_FEEDS_ROOT: {err[:300]}"
    parsed = json.loads(out)
    hits = parsed.get("cards") or parsed.get("hits") or parsed.get("results") or parsed.get("nodes") or []
    assert len(hits) > 0, (
        "W2-PATROL-008 regression: MINDIE_KB_FEEDS_ROOT ignored (0 hits without manual kb sync)"
    )


@pytest.mark.live_host
def test_regression_w2_009_lease_cli_host_state_dir_override(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W2-PATROL-009 (P2): `mindie-agent lease` supports `--host-state-dir` or `MINDIE_COORD_HOST_STATE_DIR`."""
    env = patrol_runner._clean_subprocess_env(
        config_home=tmp_path / "cfg",
        data_home=tmp_path / "data",
        extra={"MINDIE_COORD_HOST_STATE_DIR": "/tmp/mindie-qa-custom-hq"},
    )
    rc_help, out_help, _, _ = patrol_runner._run_cmd(
        [str(patrol_env.venv_cli), "lease", "acquire", "--help"],  # type: ignore[attr-defined]
        cwd=tmp_path,
        env=env,
        timeout_s=15.0,
    )
    has_flag = rc_help == 0 and ("--host-state-dir" in out_help or "--queue-dir" in out_help)
    check_env_py = (
        "from mindie_agent.coord.cli import _get_hq_client, CoordCliDeps\n"
        "cli = _get_hq_client(CoordCliDeps(), None)\n"
        "print(cli.host_state_dir)\n"
    )
    rc_env, out_env, _, _ = patrol_runner._run_cmd(
        [str(patrol_env.venv_python), "-c", check_env_py],  # type: ignore[attr-defined]
        cwd=tmp_path,
        env=env,
        timeout_s=15.0,
    )
    honors_env = rc_env == 0 and "/tmp/mindie-qa-custom-hq" in out_env
    assert has_flag or honors_env, (
        "W2-PATROL-009 regression: lease CLI lacks --host-state-dir and ignores MINDIE_COORD_HOST_STATE_DIR"
    )


@pytest.mark.live_host
def test_regression_w2_010_install_dry_run_latency_budget(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W2-PATROL-010 (P2): `mindie-agent install --host codex --dry-run` stays under 30ms CLI budget."""
    ro_cfg = tmp_path / "cfg_lat"
    ro_data = tmp_path / "data_lat"
    env = patrol_runner._clean_subprocess_env(config_home=ro_cfg, data_home=ro_data)
    durations: list[float] = []
    for _ in range(3):
        rc, _out, err, dur_ms = patrol_runner._run_cmd(
            [str(patrol_env.venv_cli), "install", "--host", "codex", "--dry-run", "--data-home", str(ro_data)],  # type: ignore[attr-defined]
            cwd=tmp_path,
            env=env,
            timeout_s=15.0,
        )
        assert rc == 0, f"install --dry-run failed: {err[:200]}"
        durations.append(dur_ms)
    median_ms = statistics.median(durations)
    assert median_ms < 30.0, (
        f"W2-PATROL-010 regression: install --dry-run CLI median={median_ms:.1f}ms exceeds <30ms budget"
    )


@pytest.mark.live_host
def test_regression_w2_011_codex_kb_schema_searchable_keywords(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W2-PATROL-011 (P2): `kb_query` & `kb_explain` descriptions include searchable 'kb' / 'knowledge base'."""
    env = patrol_runner._clean_subprocess_env(config_home=tmp_path / "cfg", data_home=tmp_path / "data")
    with patrol_runner.McpStdioClient(
        venv_python=patrol_env.venv_python,  # type: ignore[attr-defined]
        host_flag="codex",
        env=env,
        cwd=tmp_path,
    ) as mcp:
        tools = mcp.request("tools/list", {}).get("result", {}).get("tools", [])
    by_name = {t["name"]: str(t.get("description", "")) for t in tools if isinstance(t, dict)}
    for tool_name in ("kb_query", "kb_explain"):
        desc = by_name.get(tool_name, "").lower()
        assert ("kb" in desc) or ("knowledge base" in desc), (
            f"W2-PATROL-011 regression: {tool_name} description={desc!r} omits 'kb'/'knowledge base' for Codex tool_search"
        )


@pytest.mark.live_host
def test_regression_w2_012_kb_schema_token_budget_minimum_256(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W2-PATROL-012 (P2): `kb_query` & `kb_explain` `inputSchema.properties.token_budget` declares `minimum: 256`."""
    env = patrol_runner._clean_subprocess_env(config_home=tmp_path / "cfg", data_home=tmp_path / "data")
    with patrol_runner.McpStdioClient(
        venv_python=patrol_env.venv_python,  # type: ignore[attr-defined]
        host_flag="codex",
        env=env,
        cwd=tmp_path,
    ) as mcp:
        tools = mcp.request("tools/list", {}).get("result", {}).get("tools", [])
    by_name = {t["name"]: t for t in tools if isinstance(t, dict)}
    for tool_name in ("kb_query", "kb_explain"):
        tb_schema = by_name[tool_name]["inputSchema"]["properties"]["token_budget"]
        assert tb_schema.get("minimum") == 256, (
            f"W2-PATROL-012 regression: {tool_name}.token_budget schema={tb_schema!r} missing minimum=256"
        )


@pytest.mark.live_host
def test_regression_w2_013_kb_explain_intent_reference_guidance(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W2-PATROL-013 (P2): `kb_explain` schema/error clearly advises `intent='reference'` when exploring."""
    env = patrol_runner._clean_subprocess_env(config_home=tmp_path / "cfg", data_home=tmp_path / "data")
    with patrol_runner.McpStdioClient(
        venv_python=patrol_env.venv_python,  # type: ignore[attr-defined]
        host_flag="dsh",
        env=env,
        cwd=tmp_path,
    ) as mcp:
        tools = mcp.request("tools/list", {}).get("result", {}).get("tools", [])
    by_name = {t["name"]: t for t in tools if isinstance(t, dict)}
    kb_exp_schema = json.dumps(by_name["kb_explain"], ensure_ascii=False).lower()
    assert "reference" in kb_exp_schema and ("condition" in kb_exp_schema or "apply" in kb_exp_schema), (
        f"W2-PATROL-013 regression: kb_explain schema lacks clear intent='apply' vs intent='reference' guidance: {kb_exp_schema[:300]}"
    )


# ---------------------------------------------------------------------------
# Cycle 2 Regressions (W3-PATROL-001 .. W3-PATROL-004, found on wave3-hardened)
# ---------------------------------------------------------------------------


@pytest.mark.live_host
def test_regression_w3_001_dsh_index_mjs_apply_returns_void(
    patrol_runner: ModuleType,
    patrol_settings: PatrolSettings,
    patrol_env: object,
) -> None:
    """W3-PATROL-001 (P0, reopens W2-PATROL-003): Shipped DSH `index.mjs` `apply()` must return `undefined` (void).

    `@deepseek-ai/cordis` `safeCollect()` treats any non-nullish return value from `apply()` as an
    effect disposer function and throws `TypeError: Invalid effect` on plain objects such as
    `{ server, hooksCount }`, mounting 0 MCP tools on real `dsh 0.2.0-rc.2`.
    """
    if "dsh" not in patrol_settings.groups:
        pytest.skip("dsh group not enabled")
    index_mjs = Path(patrol_env.extracted_src) / "plugins" / "generated" / "dsh" / "index.mjs"  # type: ignore[attr-defined]
    if not index_mjs.is_file():
        pytest.skip(f"Shipped DSH index.mjs missing at {index_mjs}")
    node_bin = patrol_runner._resolve_host_binary("node")
    probe_js = (
        f"const mod = await import({json.dumps(index_mjs.resolve().as_uri())});\n"
        "const fakeCtx = { agents: { list: () => [] }, on: () => {}, effect: () => {} };\n"
        "const stubUrl = 'data:text/javascript,export function apply() {}';\n"
        "const ret = await mod.apply(fakeCtx, { mcpPluginUrl: stubUrl });\n"
        "const isPlainObj = ret !== null && typeof ret === 'object';\n"
        "console.log(JSON.stringify({\n"
        "  ret_type: typeof ret,\n"
        "  is_undefined: ret === undefined,\n"
        "  is_plain_object: isPlainObj,\n"
        "  keys: isPlainObj ? Object.keys(ret) : [],\n"
        "}));\n"
    )
    rc, out, err, _ = patrol_runner._run_cmd(
        [node_bin, "--input-type=module", "-e", probe_js],
        timeout_s=15.0,
    )
    assert rc == 0, (
        f"W3-PATROL-001 regression: failed to invoke shipped DSH index.mjs apply() (rc={rc}): "
        f"{patrol_runner._snippet(err, 300)}"
    )
    payload = json.loads(out.strip().splitlines()[-1])
    assert payload.get("is_undefined") is True and not payload.get("is_plain_object"), (
        f"W3-PATROL-001 regression: shipped plugins/generated/dsh/index.mjs apply() returned "
        f"non-void {payload.get('ret_type')!r} (keys={payload.get('keys')!r}); Cordis safeCollect() "
        "throws `TypeError: Invalid effect` and mounts 0 MCP tools on real dsh 0.2.0-rc.2."
    )


@pytest.mark.live_host
def test_regression_w3_002_doctor_stock_dsh_profile_not_misconfigured(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W3-PATROL-002 (P1): Stock `~/.dsh/profiles/headless/cordis.patch.yml` without mindie-agent is `not_installed`."""
    fake_home = tmp_path / "home_w3_002"
    dsh_dir = fake_home / ".dsh"
    profile_dir = dsh_dir / "profiles" / "headless"
    profile_dir.mkdir(parents=True, exist_ok=True)
    # Real stock dsh 0.2.0-rc.2 creates an empty/user cordis.patch.yml before mindie-agent is installed.
    (profile_dir / "cordis.patch.yml").write_text("[]\n", encoding="utf-8")

    cfg = tmp_path / "cfg_w3_002"
    data = tmp_path / "data_w3_002"
    env = patrol_runner._clean_subprocess_env(
        config_home=cfg,
        data_home=data,
        extra={
            "HOME": str(fake_home),
            "USERPROFILE": str(fake_home),
            "DSH_HOME": str(dsh_dir),
        },
    )
    check_py = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from mindie_agent.install.api import HostDetection\n"
        "from mindie_agent.install.hosts import DshHostInstaller\n"
        "dsh_dir = Path(sys.argv[1])\n"
        "det = HostDetection(\n"
        "    host_id='dsh',\n"
        "    installed=True,\n"
        "    binary_path=Path('/opt/homebrew/bin/dsh'),\n"
        "    config_dir=dsh_dir,\n"
        "    detected_version='0.2.0-rc.2',\n"
        ")\n"
        "health = DshHostInstaller()._verify_installed_readonly(det)\n"
        "print(json.dumps({'status': health.status, 'details': health.details}))\n"
    )
    rc, out, err, _ = patrol_runner._run_cmd(
        [str(patrol_env.venv_python), "-c", check_py, str(dsh_dir)],  # type: ignore[attr-defined]
        cwd=tmp_path,
        env=env,
        timeout_s=15.0,
    )
    assert rc == 0, f"W3-PATROL-002 check script crashed (rc={rc}): {patrol_runner._snippet(err, 300)}"
    parsed = json.loads(out.strip().splitlines()[-1])
    assert parsed.get("status") == "not_installed", (
        f"W3-PATROL-002 regression: DshHostInstaller._verify_installed_readonly returned "
        f"status={parsed.get('status')!r} (details={parsed.get('details')!r}) on stock ~/.dsh "
        "profile without mindie-agent; expected 'not_installed' so `mindie-agent doctor` exits rc=0."
    )


@pytest.mark.live_host
def test_regression_w3_003_slim_moe_remote_script_pure_stdlib(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W3-PATROL-003 (P1, reopens W2-PATROL-004): Remote `dbg slim-moe` script must be pure stdlib Python."""
    env = patrol_runner._clean_subprocess_env(
        config_home=tmp_path / "cfg_w3_003",
        data_home=tmp_path / "data_w3_003",
    )
    rc_src, script_src, err_src, _ = patrol_runner._run_cmd(
        [
            str(patrol_env.venv_python),  # type: ignore[attr-defined]
            "-c",
            "from mindie_agent.debugger.slim_moe import build_remote_slim_moe_script; "
            "print(build_remote_slim_moe_script())",
        ],
        cwd=tmp_path,
        env=env,
        timeout_s=15.0,
    )
    assert rc_src == 0 and script_src.strip(), (
        f"Failed to fetch build_remote_slim_moe_script() (rc={rc_src}): {patrol_runner._snippet(err_src, 240)}"
    )

    # 1. Static AST verification: zero mindie_agent.* imports allowed in remote payload.
    tree = ast.parse(script_src)
    forbidden_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "mindie_agent" or alias.name.startswith("mindie_agent."):
                    forbidden_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and (
            node.module == "mindie_agent" or node.module.startswith("mindie_agent.")
        ):
            forbidden_imports.append(node.module)
    assert not forbidden_imports, (
        f"W3-PATROL-003 regression: build_remote_slim_moe_script() imports {forbidden_imports!r}, "
        "crashing with ModuleNotFoundError on remote Ascend hosts without mindie_agent installed."
    )

    # 2. Live isolated stdlib-only execution (`python -I -S`, zero site-packages) on a 2-expert MoE fixture.
    in_dir = tmp_path / "moe_in"
    out_dir = tmp_path / "moe_out"
    in_dir.mkdir(parents=True, exist_ok=True)
    (in_dir / "config.json").write_text(
        json.dumps({"num_routed_experts": 2, "num_experts_per_tok": 2}) + "\n",
        encoding="utf-8",
    )
    header = {
        "model.layers.0.mlp.experts.0.w.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "model.layers.0.mlp.experts.1.w.weight": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]},
    }
    hbytes = json.dumps(header).encode("utf-8")
    (in_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + (b"\x00" * 16))

    payload_in = json.dumps(
        {"input_dir": str(in_dir), "output_dir": str(out_dir), "target_routed_experts": 1}
    )
    rc_run, out_run, err_run, _ = patrol_runner._run_cmd(
        [str(patrol_env.venv_python), "-I", "-S", "-c", script_src],  # type: ignore[attr-defined]
        cwd=tmp_path,
        env=env,
        timeout_s=20.0,
        input_text=payload_in,
    )
    assert rc_run == 0, (
        f"W3-PATROL-003 regression: remote slim-moe script failed under stdlib-only `python -I -S` "
        f"(rc={rc_run}): {patrol_runner._snippet(err_run, 300)}"
    )
    rep = json.loads(out_run.strip().splitlines()[-1])
    assert rep.get("executed_remotely") is True and (out_dir / "model.safetensors").is_file(), (
        f"W3-PATROL-003 regression: unexpected remote slim-moe output: {rep!r}"
    )


@pytest.mark.live_host
def test_regression_w3_004_mcp_kb_query_invalid_node_prefix_contract(
    patrol_runner: ModuleType,
    patrol_env: object,
    tmp_path: Path,
) -> None:
    """W3-PATROL-004 (P2): MCP `kb_query(node_prefix='mindie://')` returns structured `invalid_argument`."""
    env = patrol_runner._clean_subprocess_env(
        config_home=tmp_path / "cfg_w3_004",
        data_home=tmp_path / "data_w3_004",
        corpora_root=patrol_env.corpora_root,  # type: ignore[attr-defined]
    )
    with patrol_runner.McpStdioClient(
        venv_python=patrol_env.venv_python,  # type: ignore[attr-defined]
        host_flag="codex",
        env=env,
        cwd=tmp_path,
    ) as mcp:
        resp = mcp.call_tool(
            "kb_query",
            {
                "query": "HCCL timeout",
                "navigation_only": True,
                "node_prefix": "mindie://",
            },
        )
    is_err, txt, _ = patrol_runner._extract_tool_text(resp)
    assert is_err is True, f"Expected isError=True for invalid node_prefix='mindie://', got: {txt[:200]}"
    payload = json.loads(txt)
    assert payload.get("error_code") == "invalid_argument", (
        f"W3-PATROL-004 regression: expected error_code='invalid_argument', got {payload!r}"
    )
    assert payload.get("submission_state") == "not_sent", (
        f"W3-PATROL-004 regression: read-only invalid arg must be submission_state='not_sent', got {payload!r}"
    )
    assert payload.get("outcome") == "failed", (
        f"W3-PATROL-004 regression: read-only invalid arg must be outcome='failed' (never 'unknown'), got {payload!r}"
    )
    assert payload.get("reportable") is False, (
        f"W3-PATROL-004 regression: invalid caller input must be reportable=False, got {payload!r}"
    )
    repair = payload.get("input_repair")
    assert isinstance(repair, dict) and repair.get("field") and repair.get("suggestion"), (
        f"W3-PATROL-004 regression: missing actionable input_repair hint in {payload!r}"
    )
