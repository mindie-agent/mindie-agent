# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock regression tests for wheelhouse cache bypass and standalone install.py isolation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from mindie_agent.core.outcome import OutcomeState
from mindie_agent.install import updater

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SCRIPT = REPO_ROOT / "scripts" / "install.py"


def _write_synthetic_wheel(
    wh_dir: Path,
    *,
    version: str,
    marker: str,
) -> Path:
    wh_dir.mkdir(parents=True, exist_ok=True)
    whl = wh_dir / f"mindie_agent-{version}-py3-none-any.whl"
    dist = f"mindie_agent-{version}.dist-info"
    files = {
        "mindie_agent/__init__.py": f'__version__ = "{version}"\nBUILD_MARKER = "{marker}"\n',
        "mindie_agent/__main__.py": (
            "import json, sys\n"
            "import mindie_agent\n"
            "if sys.argv[1:3] == ['mcp', 'serve']:\n"
            "    for line in sys.stdin:\n"
            "        if not line.strip(): continue\n"
            "        req = json.loads(line)\n"
            "        rid = req.get('id')\n"
            "        m = req.get('method')\n"
            "        if m == 'initialize':\n"
            "            res = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}, 'serverInfo': {'name': 'm', 'version': mindie_agent.__version__}}\n"
            "        else:\n"
            "            res = {'tools': [{'name': 'kb_query'}, {'name': 'kb_explain'}]}\n"
            "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')\n"
            "        sys.stdout.flush()\n"
            "    raise SystemExit(0)\n"
        ),
        "mindie_agent/install/__init__.py": "",
        "mindie_agent/install/installer.py": (
            "import json, sys\n"
            "import mindie_agent\n"
            "if __name__ == '__main__':\n"
            "    hosts = [sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == '--host']\n"
            "    receipts = [{'host_id': h, 'outcome': 'succeeded', 'message': f'registered:{mindie_agent.BUILD_MARKER}'} for h in hosts]\n"
            "    sys.stdout.write(json.dumps(receipts) + '\\n')\n"
        ),
        f"{dist}/METADATA": f"Metadata-Version: 2.1\nName: mindie-agent\nVersion: {version}\n",
        f"{dist}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{dist}/RECORD": "",
    }
    with zipfile.ZipFile(whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return whl


def _read_slot_marker(data_home: Path, slot_id: str) -> str:
    py = updater.slot_python_path(data_home / "runtime" / "runtimes" / slot_id)
    out = subprocess.run(
        [str(py), "-I", "-B", "-c", "import mindie_agent; print(mindie_agent.BUILD_MARKER)"],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


@pytest.mark.tier1
def test_update_apply_same_version_local_wheelhouse_bypasses_uv_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rebuilding a 0.2.0 wheel in the same wheelhouse dir must install new bytes without --no-uv or --allow-same-version."""
    data_home = tmp_path / "data"
    config_home = tmp_path / "config"
    wh = tmp_path / "wheelhouse"
    uv_cache = data_home / "uv-cache"
    monkeypatch.setenv("UV_CACHE_DIR", str(uv_cache))

    _write_synthetic_wheel(wh, version="0.2.0", marker="BUILD_V1")
    r1 = updater.apply_update(
        data_home=data_home,
        config_home=config_home,
        wheelhouse_dir=wh,
        airgap=True,
        skip_corpora=True,
        refresh_hosts=False,
    )
    assert r1.outcome is OutcomeState.SUCCEEDED, r1.message
    assert r1.slot_id is not None
    assert _read_slot_marker(data_home, r1.slot_id) == "BUILD_V1"

    # Overwrite the exact same wheel filename with new bytes (same version 0.2.0).
    _write_synthetic_wheel(wh, version="0.2.0", marker="BUILD_V2")
    r2 = updater.apply_update(
        data_home=data_home,
        config_home=config_home,
        wheelhouse_dir=wh,
        airgap=True,
        skip_corpora=True,
        refresh_hosts=False,
    )
    assert r2.outcome is OutcomeState.SUCCEEDED, r2.message
    assert r2.slot_id is not None and r2.slot_id != r1.slot_id
    assert _read_slot_marker(data_home, r2.slot_id) == "BUILD_V2"

    # True downgrade must still be refused.
    wh_old = tmp_path / "wheelhouse_old"
    _write_synthetic_wheel(wh_old, version="0.1.9", marker="OLD_019")
    r_down = updater.apply_update(
        data_home=data_home,
        config_home=config_home,
        wheelhouse_dir=wh_old,
        airgap=True,
        skip_corpora=True,
        refresh_hosts=False,
    )
    assert r_down.outcome is OutcomeState.FAILED
    assert r_down.error_code == "DOWNGRADE_FORBIDDEN"


@pytest.mark.tier1
def test_standalone_install_py_ignores_ambient_cwd_mindie_agent_and_uv_cache(
    tmp_path: Path,
) -> None:
    """Running scripts/install.py from a CWD with a stale mindie_agent/ checkout must never hijack the install."""
    poisoned_cwd = tmp_path / "stale_checkout"
    stale_pkg = poisoned_cwd / "mindie_agent" / "install"
    stale_pkg.mkdir(parents=True)
    (poisoned_cwd / "mindie_agent" / "__init__.py").write_text("", encoding="utf-8")
    (stale_pkg / "__init__.py").write_text("", encoding="utf-8")
    (stale_pkg / "installer.py").write_text(
        'raise AssertionError("ambient stale checkout hijacked standalone install.py!")\n',
        encoding="utf-8",
    )

    home = tmp_path / "home"
    home.mkdir()
    data_home = tmp_path / "data"
    config_home = tmp_path / "config"
    wh = tmp_path / "wheelhouse"
    _write_synthetic_wheel(wh, version="0.2.0", marker="STANDALONE_V1")

    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "USERPROFILE": str(home),
        "UV_CACHE_DIR": str(data_home / "uv-cache"),
    }
    extra = ["--no-uv"] if shutil.which("uv") is None else []

    p1 = subprocess.run(
        [
            sys.executable,
            str(INSTALL_SCRIPT),
            "--wheelhouse",
            str(wh),
            "--host",
            "zcode",
            "--skip-corpora",
            "--non-interactive",
            "--data-home",
            str(data_home),
            "--config-home",
            str(config_home),
            "--json",
            *extra,
        ],
        cwd=str(poisoned_cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p1.returncode == 0, f"stdout={p1.stdout}\nstderr={p1.stderr}"
    rec1 = json.loads(p1.stdout)
    assert rec1["outcome"] == "succeeded"
    assert _read_slot_marker(data_home, rec1["slot_id"]) == "STANDALONE_V1"
    assert rec1["host_receipts"][0]["message"] == "registered:STANDALONE_V1"

    # Overwrite wheel in-place with same version 0.2.0 and upgrade from poisoned CWD.
    _write_synthetic_wheel(wh, version="0.2.0", marker="STANDALONE_V2")
    p2 = subprocess.run(
        [
            sys.executable,
            str(INSTALL_SCRIPT),
            "--upgrade",
            "--wheelhouse",
            str(wh),
            "--host",
            "zcode",
            "--skip-corpora",
            "--non-interactive",
            "--data-home",
            str(data_home),
            "--config-home",
            str(config_home),
            "--json",
            *extra,
        ],
        cwd=str(poisoned_cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p2.returncode == 0, f"stdout={p2.stdout}\nstderr={p2.stderr}"
    rec2 = json.loads(p2.stdout)
    assert rec2["outcome"] == "succeeded"
    assert rec2["slot_id"] != rec1["slot_id"]
    assert _read_slot_marker(data_home, rec2["slot_id"]) == "STANDALONE_V2"
    assert rec2["host_receipts"][0]["message"] == "registered:STANDALONE_V2"
