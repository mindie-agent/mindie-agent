# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for private network literals at prose boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest
from mindie_agent.core.redact import redact_local, scan_source_files


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("raw", "expected", "rule"),
    [
        ("Could not contact 10." "23.45.67.", "Could not contact [REDACTED:PRIVATE_IP].", "r4_rfc1918_10"),
        ("Relay was 192.168." "71.23...", "Relay was [REDACTED:PRIVATE_IP]...", "r4_rfc1918_192"),
        ("Use 172." "16.42.9, please.", "Use [REDACTED:PRIVATE_IP], please.", "r4_rfc1918_172"),
        ("Gateway 100." "64.20.30.", "Gateway [REDACTED:PRIVATE_IP].", "r4_cgnat_100"),
    ],
)
def test_private_ipv4_with_sentence_punctuation(raw: str, expected: str, rule: str) -> None:
    result, _ = redact_local(raw)
    assert result.redacted_text == expected
    assert [finding.rule_id for finding in result.findings] == [rule]


@pytest.mark.tier0
def test_dotted_versions_and_public_dns_remain_clean() -> None:
    raw = "version 10." "23.45.67. Extended token 192.168." "71.23.5. Public host node.internal.example.com."
    result, _ = redact_local(raw)
    assert result.redacted_text == raw
    assert result.findings == ()


@pytest.mark.tier0
def test_private_dns_urls_and_bare_hostnames() -> None:
    raw = (
        "Private endpoints https://worker-17." "internal/api and compute-22.cluster." "internal failed. "
        "Also service.ns.svc.cluster." "local and cache." "corp."
    )
    result, _ = redact_local(raw)
    assert result.redacted_text == (
        "Private endpoints https://[REDACTED:INTERNAL_HOST]/api and [REDACTED:INTERNAL_HOST] failed. "
        "Also [REDACTED:INTERNAL_HOST] and [REDACTED:INTERNAL_HOST]."
    )
    assert [finding.rule_id for finding in result.findings] == ["r4_internal_domain"] * 4


@pytest.mark.tier0
def test_python_source_checks_hostname_literals_and_comments(tmp_path: Path) -> None:
    source = tmp_path / "worker.py"
    source.write_text(
        "worker = threading.local()\n"
        "target = 'worker-17." "internal'\n"
        "# Peer service.ns.svc.cluster." "local\n",
        encoding="utf-8",
    )
    findings = scan_source_files([source], repo_root=tmp_path)
    assert [(item.rule_id, item.line, item.col) for item in findings] == [
        ("r4_internal_domain", 2, 11), ("r4_internal_domain", 3, 8),
    ]
