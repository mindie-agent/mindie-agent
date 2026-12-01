# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-3 TRUE-RED tests for 8th CI gate `scripts/ci/check_enterprise_net_invariants.py` (`ENT-T1-08`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from mindie_agent.core.io import atomic_write_text

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_enterprise_net_invariants.py"


def _load_gate() -> ModuleType:
    assert GATE_SCRIPT.is_file(), f"Missing 8th CI gate: {GATE_SCRIPT}"
    spec = importlib.util.spec_from_file_location("check_enterprise_net_invariants", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.tier0
def test_ent001_bans_tls_bypasses_and_schannel_forcing_while_ignoring_docstrings() -> None:
    """ENT001: Catch CERT_NONE, _create_unverified_context, verify=False, --insecure, sslVerify=false, schannel."""
    gate = _load_gate()

    for bad_py in (
        "import ssl\nctx = ssl.create_default_context()\nctx.verify_mode = ssl.CERT_NONE\n",
        "import ssl\nctx = ssl._create_unverified_context()\n",
        "def fetch(req):\n    return req.get('https://x', verify=False)\n",
        "CMD = ['curl', '--insecure', 'https://example.com']\n",
        "GIT = ['git', '-c', 'http.sslVerify=false', 'clone', 'https://example.com']\n",
        "GIT = ['git', '-c', 'http.sslBackend=schannel', 'clone', 'https://example.com']\n",
    ):
        hits = gate.scan_python_source(bad_py, 'mindie_agent/demo/net_bad.py')
        assert any("ENT001" in h for h in hits), f"Expected ENT001 for:\n{bad_py}\nGot: {hits}"

    # Docstring/comment mentioning forbidden patterns must NOT false-positive
    doc_only = (
        '"""Never use CERT_NONE, verify=False, --insecure, http.sslVerify=false, or http.sslBackend=schannel."""\n'
        "# Do not set ssl._create_unverified_context\n"
        "SAFE = True\n"
    )
    assert gate.scan_python_source(doc_only, 'mindie_agent/core/net.py') == []

    # Shell / PowerShell wrapper checks
    for bad_sh in (
        "curl --insecure https://example.com/install.py\n",
        "curl -fsSLk https://example.com/install.py\n",
        "git -c http.sslVerify=false pull\n",
        "Invoke-WebRequest -SkipCertificateCheck https://example.com\n",
    ):
        hits = gate.scan_script_text(bad_sh, "install.sh")
        assert any("ENT001" in h for h in hits), f"Expected ENT001 for shell:\n{bad_sh}\nGot: {hits}"


@pytest.mark.tier0
def test_ent002_bans_raw_urlopen_and_raw_ssl_context_outside_core_net() -> None:
    """ENT002: Ban raw urllib.request.urlopen and ssl.create_default_context outside core/net.py."""
    gate = _load_gate()

    for bad_py in (
        "import urllib.request\nurllib.request.urlopen('https://example.com')\n",
        "from urllib.request import urlopen\nurlopen('https://example.com')\n",
        "from urllib.request import urlopen as raw_open\nraw_open('https://example.com')\n",
        "import ssl\nctx = ssl.create_default_context()\n",
    ):
        hits = gate.scan_python_source(bad_py, 'mindie_agent/install/channel.py')
        assert any("ENT002" in h for h in hits), f"Expected ENT002 for:\n{bad_py}\nGot: {hits}"

    # Allowed inside the core network gatekeeper and standalone installer
    inside_net = "import ssl\nctx = ssl.create_default_context()\n"
    assert gate.scan_python_source(inside_net, 'mindie_agent/core/net.py') == []
    assert gate.scan_python_source(inside_net, "scripts/install.py") == []


@pytest.mark.tier0
def test_ent003_bans_hardcoded_github_default_org_urls_and_defaults() -> None:
    """ENT003: Catch hardcoded GitHub defaults contradicting single-repo GitCode authority."""
    gate = _load_gate()

    for bad_py in (
        'DEFAULT_URL = "https://github.com/Ascend/MindIE-Agent/releases"\n',
        'DEFAULT_URL = "https://github.com/mindie-agent/harness"\n',
        'parser.add_argument("--provider", default="github")\n',
    ):
        hits = gate.scan_python_source(bad_py, 'mindie_agent/install/channel.py')
        assert any("ENT003" in h for h in hits), f"Expected ENT003 for:\n{bad_py}\nGot: {hits}"

    # GitCode canonical default passes
    good_py = (
        'DEFAULT_URL = "https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json"\n'
        'parser.add_argument("--provider", choices=("gitcode", "github"), default="gitcode")\n'
    )
    assert gate.scan_python_source(good_py, 'mindie_agent/install/channel.py') == []


@pytest.mark.tier0
def test_ent004_and_ent005_enforce_p28_skill_budget_and_doc_ref_anchors(tmp_path: Path) -> None:
    """ENT004 (P2.8 SKILL.md <=20L/<=600tok & zero install prose) and ENT005 (doc_ref anchor bijection)."""
    gate = _load_gate()
    repo = tmp_path / "repo"

    # Seed minimal valid repo structure
    skill_ok = repo / "plugins" / "generated" / "codex" / "skills" / "mindie-agent" / "SKILL.md"
    skill_ok.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(skill_ok, "# MindIE Agent\nUse kb_query and mindie-agent --schema.\n")

    net_py = repo / "mindie_agent" / "core" / "net.py"
    net_py.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        net_py,
        '_DOC_BASE = "docs/install/enterprise-network.md"\n'
        'A = f"{_DOC_BASE}#profile-a-proxy-mitm-ca"\n'
        'B = f"{_DOC_BASE}#profile-d-airgap"\n',
    )

    # 1. Missing docs/install/enterprise-network.md -> ENT005 fails honestly
    hits_missing = gate.check_doc_ref_anchors(repo)
    assert any("ENT005" in h for h in hits_missing), f"Expected ENT005 for missing doc: {hits_missing}"

    # 2. Doc present but missing #profile-d-airgap anchor -> ENT005 fails
    doc_file = repo / "docs" / "install" / "enterprise-network.md"
    doc_file.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(doc_file, "# Enterprise Network\n\n## Profile A: Proxy MITM CA {#profile-a-proxy-mitm-ca}\n")
    hits_partial = gate.check_doc_ref_anchors(repo)
    assert any("profile-d-airgap" in h for h in hits_partial), f"Expected missing anchor hit: {hits_partial}"

    # 3. Both anchors present -> ENT005 passes
    atomic_write_text(
        doc_file,
        "# Enterprise Network\n\n"
        "## profile-a-proxy-mitm-ca\n\n"
        "## profile-d-airgap\n",
    )
    assert gate.check_doc_ref_anchors(repo) == []

    # 4. P2.8 SKILL.md checks: clean passes, >20L or enterprise prose fails
    assert gate.check_skill_p28(repo) == []
    atomic_write_text(skill_ok, "\n".join(f"line {i}" for i in range(25)) + "\n")
    assert any("ENT004" in h for h in gate.check_skill_p28(repo))

    atomic_write_text(skill_ok, "# MindIE\nRun install.sh --ca-bundle /etc/ca.pem with HTTPS_PROXY.\n")
    assert any("ENT004" in h for h in gate.check_skill_p28(repo))


@pytest.mark.tier0
def test_ent001_permits_gated_opt_in_in_gatekeepers_while_banning_silent_or_outside_bypass() -> None:
    """ENT001: Permit gated MINDIE_INSECURE_TLS/--insecure in net gatekeepers; reject unguarded or outside bypasses."""
    gate = _load_gate()

    # 1. Gated opt-in inside allowed gatekeeper files passes ENT001
    gated_net_py = (
        "import os, ssl\n"
        "def build_ssl_context(*, insecure_tls=False):\n"
        "    if insecure_tls or os.environ.get('MINDIE_INSECURE_TLS') == '1':\n"
        "        ctx = ssl.create_default_context()\n"
        "        ctx.check_hostname = False\n"
        "        ctx.verify_mode = ssl.CERT_NONE\n"
        "        return ctx\n"
        "    return ssl.create_default_context()\n"
    )
    assert gate.scan_python_source(gated_net_py, 'mindie_agent/core/net.py') == []
    assert gate.scan_python_source(gated_net_py, "scripts/install.py") == []

    gated_cli_py = (
        "import os\n"
        "def setup(parser, ns):\n"
        "    parser.add_argument('--insecure', action='store_true')\n"
        "    if ns.insecure:\n"
        "        os.environ['MINDIE_INSECURE_TLS'] = '1'\n"
    )
    assert gate.scan_python_source(gated_cli_py, 'mindie_agent/install/cli.py') == []

    gated_sh = (
        "print_help() {\n"
        "    cat <<'EOF'\n"
        "usage: install.sh [--insecure]\n"
        "EOF\n"
        "}\n"
        "INSECURE_TLS=0\n"
        'if [ "${MINDIE_INSECURE_TLS:-}" = "1" ]; then INSECURE_TLS=1; fi\n'
        'case "$1" in\n'
        "    --insecure)\n"
        "        INSECURE_TLS=1\n"
        "        ;;\n"
        "esac\n"
        'if [ "$INSECURE_TLS" -eq 1 ]; then\n'
        "    curl -k https://example.com/install.py\n"
        "fi\n"
    )
    assert gate.scan_script_text(gated_sh, "install.sh") == []

    # 2. Same gated CERT_NONE / --insecure OUTSIDE gatekeepers MUST still fail ENT001!
    for outside_path in ('mindie_agent/remote/client.py', 'mindie_agent/install/updater.py'):
        hits_out = gate.scan_python_source(gated_net_py, outside_path)
        assert any("ENT001" in h for h in hits_out), f"Expected ENT001 outside gatekeepers ({outside_path}): {hits_out}"

    # 3. Unguarded CERT_NONE / verify=False / _create_unverified_context / schannel MUST fail even inside gatekeepers!
    for forbidden_in_gk in (
        "import ssl\nctx = ssl.create_default_context()\nctx.verify_mode = ssl.CERT_NONE\n",
        "import ssl\nMINDIE_INSECURE_TLS = '1'\nctx = ssl._create_unverified_context()\n",
        "MINDIE_INSECURE_TLS = '1'\nreq.get('https://x', verify=False)\n",
        "MINDIE_INSECURE_TLS = '1'\nGIT = ['git', '-c', 'http.sslBackend=schannel']\n",
    ):
        hits_gk = gate.scan_python_source(forbidden_in_gk, 'mindie_agent/core/net.py')
        assert any("ENT001" in h for h in hits_gk), f"Expected ENT001 inside gatekeeper for:\n{forbidden_in_gk}\nGot: {hits_gk}"

    # 4. Unconditional top-level curl -k or schannel in install.sh STILL fails even if MINDIE_INSECURE_TLS appears
    bad_sh_uncond = (
        'MINDIE_INSECURE_TLS="${MINDIE_INSECURE_TLS:-0}"\n'
        "curl -fsSLk https://example.com/install.py\n"
    )
    assert any("ENT001" in h for h in gate.scan_script_text(bad_sh_uncond, "install.sh"))


@pytest.mark.case_timeout(120)
@pytest.mark.tier0
def test_real_repo_passes_all_enterprise_network_invariants() -> None:
    """Enforce every repository-level enterprise rule, including ENT002 and ENT005."""
    violations = _load_gate().check_repo(REPO_ROOT)
    assert violations == [], "Enterprise network violations:\n" + "\n".join(violations)
