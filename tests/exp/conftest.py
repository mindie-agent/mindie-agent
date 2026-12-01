# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Isolated real Git history for experiment fingerprint tests."""

from pathlib import Path

import pytest
from mindie_agent.core.api import Deadline, ProcessSpec, resolve_git, run_owned


@pytest.fixture
def git_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    git = resolve_git()
    assert git and git.is_file()

    def run_git(*args: str) -> str:
        result = run_owned(ProcessSpec(
            (str(git), *args), Deadline.from_timeout(10), cwd=repo,
            env_overrides=(
                ("GIT_AUTHOR_NAME", "Test Author"),
                ("GIT_AUTHOR_EMAIL", "author@example.com"),
                ("GIT_COMMITTER_NAME", "Test Author"),
                ("GIT_COMMITTER_EMAIL", "author@example.com"),
                ("GIT_CONFIG_NOSYSTEM", "1"),
            ),
        ))
        assert result.exit_code == 0, result.stderr
        return result.stdout.decode().strip()

    run_git("init", "-q", "--object-format=sha1")
    (repo / "kernel.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    run_git("add", "kernel.py")
    tree = run_git("write-tree")
    head = run_git("commit-tree", tree, "-m", "Test fixture")
    run_git("update-ref", "HEAD", head)
    return repo, head
