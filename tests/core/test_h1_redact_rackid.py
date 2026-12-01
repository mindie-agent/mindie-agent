# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regressions for standalone internal rack ID & Ascend/vLLM env secret redaction."""

from __future__ import annotations

import pytest

from mindie_agent.core.redact import redact_local


@pytest.mark.tier0
def test_redact_recognizes_quoted_version_keys_but_masks_host_ips() -> None:
    private_ip = "10." + "2.3.4"

    version, _ = redact_local(f'{{"version":"{private_ip}"}}')
    host, _ = redact_local(f'{{"host":"{private_ip}"}}')
    assert private_ip in version.redacted_text
    assert private_ip not in host.redacted_text


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("raw", "secret_token"),
    [
        ("Failed connecting to rack06 during HCCL init", "rack06"),
        ("Host rack08 unreachable on RoCE port", "rack08"),
        ("Log path /var/log/rack-06/plog-rank0.log", "rack-06"),
        ("Cluster topology slot rack_12 degraded", "rack_12"),
        ("UPPERCASE RACK09 heartbeat lost", "RACK09"),
        ("dc1-rack06." + "internal timed out", "rack06"),
        ("file plog_rack06_rank0.log", "rack06"),
        ("VLLM_API_KEY=custom_vllm_secret_9876", "custom_vllm_secret_9876"),
        ("HUGGING_FACE_HUB_TOKEN=custom_hf_secret_9876", "custom_hf_secret_9876"),
    ],
)
def test_h1_redact_standalone_rack_ids_and_vllm_hf_secrets(raw: str, secret_token: str) -> None:
    """RC3A-CTX06-REDACT-RACKID-001: Standalone rack IDs and vLLM/HF env tokens redact cleanly."""
    res, _ = redact_local(raw)
    assert secret_token not in res.redacted_text, (
        f"Expected {secret_token!r} to be redacted in {raw!r}, got {res.redacted_text!r}"
    )
    assert res.findings, f"Expected redaction finding for {raw!r}"


@pytest.mark.tier0
@pytest.mark.parametrize(
    "benign",
    [
        "Mount the server into the storage rack carefully.",
        "rack-mounted power shelf ok",
        "trace track06 completed without error",
        "backtrack-06 step finished",
        "crack_12 test fixture",
        "racks06 plural non-id",
        "identifier rack06a is alphanumeric suffix",
    ],
)
def test_h1_redact_rack_id_avoids_english_and_substring_false_positives(benign: str) -> None:
    """RC3A-CTX06-REDACT-RACKID-001: Generic 'rack' and substrings like 'track06' are NOT redacted."""
    res, _ = redact_local(benign)
    assert res.redacted_text == benign, f"False positive redaction on {benign!r}: {res.redacted_text!r}"
    assert not res.findings
