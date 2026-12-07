# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline install CLI coverage for directory wheelhouse checksums."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.io import sha256_file
from mindie_agent.core.outcome import ExitCode

from .test_install_and_updater import _build_synthetic_wheel, _pack_wheelhouse_tar
from .test_p1c_install_uninstall_8host import _build_corpora_tarball


@pytest.mark.tier1
def test_install_directory_wheelhouse_uses_only_local_wheel_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    release_drop = tmp_path / "release_drop"
    wheelhouse = release_drop / "wheelhouse"
    wheel = _build_synthetic_wheel(wheelhouse, "0.2.0")
    archive = release_drop / "mindie-agent-0.2.0-wheelhouse.tar.gz"
    archive_sha, _ = _pack_wheelhouse_tar(wheelhouse, archive)
    corpora, corpora_sha = _build_corpora_tarball(release_drop / "mindie-corpora-0.2.0.tar.gz")
    (release_drop / "SHA256SUMS").write_text(
        f"{archive_sha}  {archive.name}\n{corpora_sha}  {corpora.name}\n", encoding="utf-8",
    )
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    args = [
        "install", "--wheelhouse-dir", str(wheelhouse), "--host", "codex",
        "--data-home", str(tmp_path / "data"), "--config-home", str(tmp_path / "config"),
        "--no-uv", "--non-interactive", "--json",
    ]

    result = cli_main(args)
    output = capsys.readouterr()
    assert result == ExitCode.OK, output
    assert json.loads(output.out)["outcome"] == "succeeded"

    (wheelhouse / "SHA256SUMS").write_text(f"{sha256_file(wheel)}  {wheel.name}\n", encoding="utf-8")
    with wheel.open("ab") as stream:
        stream.write(b"tampered wheel")

    result = cli_main(args)
    output = capsys.readouterr()
    assert result == ExitCode.PRECONDITION_DENIED, output
    assert json.loads(output.out)["error_code"] == "WHEELHOUSE_CHECKSUM_MISMATCH"
