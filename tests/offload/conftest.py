# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared pytest fixtures for tests/offload."""

from __future__ import annotations

from tests.offload.test_executor_hardening import local_staging
from tests.offload.test_t1p_offload_lease_gate import loopback_host_queue
from tests.remote.test_remote_ops import isolated_env, loopback_ssh

__all__ = ("isolated_env", "local_staging", "loopback_host_queue", "loopback_ssh")
