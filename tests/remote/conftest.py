# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Remote test environment defaults for minimal containers lacking openssh-client."""

from __future__ import annotations

import os
import shutil

import pytest
from tests.remote.test_remote_ops import isolated_env, local_worker_pool, loopback_ssh

__all__ = ("isolated_env", "local_worker_pool", "loopback_ssh")


@pytest.fixture(autouse=True)
def _ensure_ssh_keygen_on_path(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    if shutil.which("ssh-keygen") is not None or os.name != "posix":
        return
    fake_bin = tmp_path_factory.mktemp("remote_fake_bin")
    keygen = fake_bin / "ssh-keygen"
    keygen.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    keygen.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake_bin), prepend=os.pathsep)
