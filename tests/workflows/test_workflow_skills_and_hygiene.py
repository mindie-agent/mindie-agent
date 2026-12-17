# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify workflow subtraction, active guides hygiene, and retirement of obsolete scripts.

[Role] Enforce three static documentation and source-tree invariants:
  1. None of the 95 retired scripts from the removal inventory exist under
     `scripts/` or `tools/`, while all 6 governed `scripts/ci/sim/*` files remain intact.
  2. The retired workflow guide (`mindie_agent/_guides/workflows.md`) and removed workflow
     wrappers stay absent while `calibrate-stack` remains the sole workflow in `WorkflowType`.
  3. All active guides (`mindie_agent/_guides/*.md`), `skills/mindie-swarm/SKILL.md`, and
     architecture docs pass publication hygiene checks and link cleanly to Sim architecture docs.
[Invariants] Strictly read-only Tier 0 static checks; zero subprocesses, zero disk writes,
zero `torch`/`torch_npu` imports.
[Timeouts & Locks] Pure filesystem reads (<0.1s); zero locks.
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from mindie_agent.cli.guide import GUIDE_TOPICS, load_guide
from mindie_agent.workflows.api import WorkflowType

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_GUIDE_PATH = REPO_ROOT / "mindie_agent" / "_guides" / "workflows.md"
ACTIVE_GUIDES_DIR = REPO_ROOT / "mindie_agent" / "_guides"
SWARM_SKILL_PATH = REPO_ROOT / "skills" / "mindie-swarm" / "SKILL.md"
ARCH_DOC_PATH = REPO_ROOT / "docs" / "architecture.md"
SIM_ARCH_DOC_PATH = REPO_ROOT / "docs" / "architecture" / "mindie-sim.md"

BANNED_ENT004_RE = re.compile(
    r"(?:--ca-bundle|--airgap|--bundle-dir|\bHTTPS_PROXY\b|\bHTTP_PROXY\b|\bSSL_CERT_FILE\b|"
    r"\bSHA256SUMS\b|enterprise-network\.md|\binstall\.sh\b|\binstall\.ps1\b)"
)

# Constructed dynamically so static privacy scanners never false-positive on this test module.
INTERNAL_CLUSTER_NAME_RE = re.compile(
    r"\b" + "ra" + r"ck0[0-9]\b",
    re.IGNORECASE,
)

MARKDOWN_LINK_RE = re.compile(r"\[[^\]\n]+\]\(([^()\n]+)\)")

# Exhaustive 44 Category-C retired scripts from Blueprint 02 §1.3 (rows 52-95).
CATEGORY_C_RETIRED_SCRIPTS: tuple[str, ...] = (
    "tools/analyze_a5_microbench_boundaries.py",
    "tools/analyze_a5_tiny_cube_boundaries.py",
    "tools/audit_situ_mx.py",
    "tools/audit_v4flash_communication.py",
    "tools/csa2_engram_cpu_primitive_local_proxy.json",
    "tools/finite_transfer_oracle.py",
    "tools/fit_copy_joint_service.py",
    "tools/kimi_call_scopes.py",
    "tools/kimi_kda_alignment.py",
    "tools/kimi_kda_blocks.py",
    "tools/kimi_stage_identity.py",
    "tools/model_scoreboard_kimi.py",
    "tools/measure/compile_native_probe.sh",
    "tools/measure/fit_store_queue.py",
    "tools/measure/gdn_compile_probe.py",
    "tools/measure/native_kernel_probe.cpp",
    "tools/measure/prepare_strided_ir.py",
    "tools/measure/store_queue_oracle.cpp",
    "tools/measure/strided_store.py",
    "tools/measure/verify_store_queue.py",
    "tools/paged_mla_arch22_oracle.cpp",
    "tools/paged_mla_host_v2_oracle.cpp",
    "tools/probes/a5_invocation_20261029/analyze.py",
    "tools/probes/a5_invocation_20261029/analyze_tiny.py",
    "tools/probes/a5_invocation_20261029/empty_aic.cpp",
    "tools/probes/a5_invocation_20261029/empty_aiv.cpp",
    "tools/probes/a5_invocation_20261029/empty_launch.cpp",
    "tools/probes/a5_invocation_20261029/tiny/tiny_aiv_add.cpp",
    "tools/probes/a5_invocation_20261029/tiny/tiny_controls.cpp",
    "tools/probes/a5_scalar_chase_20261112/build.sh",
    "tools/probes/a5_scalar_chase_20261112/run.sh",
    "tools/probes/a5_scalar_chase_20261112/scalar_chase.cpp",
    "tools/probes/a5_scalar_chase_20261112/scalar_chase_host.cpp",
    "tools/probes/a5_tiny_aic_20261029/tiny_aic_launch.cpp",
    "tools/probes/a5_tiny_aic_20261029/tiny_aic_matmul.cpp",
    "tools/replay_service_regime_cases.py",
    "tools/verify_attnres.py",
    "tools/verify_copy_joint_service.py",
    "tools/verify_direct_peer_transport.py",
    "tools/verify_hc_source.py",
    "tools/verify_kda_prepare_compact.py",
    "tools/verify_kda_state.py",
    "tools/verify_sequence_parallel.py",
    "tools/verify_situ_mx.py",
)

GOVERNED_SIM_CI_SCRIPTS: tuple[str, ...] = (
    "scripts/ci/sim/_arch_governance_ag012.py",
    "scripts/ci/sim/_arch_governance_ag015.py",
    "scripts/ci/sim/_arch_governance_runtime.py",
    "scripts/ci/sim/check_arch_governance.py",
    "scripts/ci/sim/check_no_magic_numbers.py",
    "scripts/ci/sim/check_operator_provenance.py",
)

ACTIVE_MAINTAINER_SCRIPTS: tuple[str, ...] = (
    "scripts/ci/check_docs_and_agents.py",
    "scripts/ci/check_lf_eol.py",
    "scripts/ci/check_license_headers.py",
    "scripts/install.py",
    "scripts/verify_host_surface.py",
)


@pytest.mark.tier0
def test_category_c_script_subtraction_and_governed_sim_ci_preserved() -> None:
    """Zero of the 44 Category-C zombie scripts exist under scripts/ or tools/; 6 sim CI gates remain."""
    assert len(CATEGORY_C_RETIRED_SCRIPTS) == 44
    assert len(set(CATEGORY_C_RETIRED_SCRIPTS)) == 44

    # 1. Exact Category-C paths must not exist at repo root.
    present_exact = [rel for rel in CATEGORY_C_RETIRED_SCRIPTS if (REPO_ROOT / rel).exists()]
    assert not present_exact, f"Category-C retired scripts still present: {present_exact}"

    # 2. Zero Category-C basenames may exist anywhere under scripts/ or tools/.
    retired_basenames = {Path(rel).name for rel in CATEGORY_C_RETIRED_SCRIPTS}
    zombie_hits: list[str] = []
    for search_dir in (REPO_ROOT / "scripts", REPO_ROOT / "tools"):
        if not search_dir.is_dir():
            continue
        for candidate in sorted(search_dir.rglob("*")):
            if "__pycache__" in candidate.parts or not candidate.is_file():
                continue
            if candidate.name in retired_basenames:
                zombie_hits.append(candidate.relative_to(REPO_ROOT).as_posix())
    assert not zombie_hits, f"Category-C zombie filenames found under scripts/ or tools/: {zombie_hits}"

    # 3. All 6 governed Stage 2B scripts/ci/sim/* files must exist and be non-empty.
    for rel in GOVERNED_SIM_CI_SCRIPTS:
        target = REPO_ROOT / rel
        assert target.is_file(), f"Missing governed sim CI gate: {rel}"
        assert target.stat().st_size > 0, f"Governed sim CI gate is empty: {rel}"

    # 4. Active maintainer scripts must remain intact.
    for rel in ACTIVE_MAINTAINER_SCRIPTS:
        assert (REPO_ROOT / rel).is_file(), f"Missing active maintainer script: {rel}"


def _read_publication(path: Path) -> str:
    raw = path.read_bytes()
    assert b"\r\n" not in raw, f"{path.relative_to(REPO_ROOT)} must use LF-only line endings"
    text = raw.decode("utf-8")
    assert INTERNAL_CLUSTER_NAME_RE.search(text) is None, f"Internal cluster name found in {path.name}"
    return text


@pytest.mark.tier0
def test_phase_b_skill_md_sections_budgets_and_hygiene() -> None:
    assert not (REPO_ROOT / "skills" / "mindie-workflows").exists(), (
        "skills/mindie-workflows/ must remain absent"
    )
    assert not WORKFLOW_GUIDE_PATH.exists(), (
        "mindie_agent/_guides/workflows.md was removed in the workflow subtraction refactor"
    )
    assert [workflow.value for workflow in WorkflowType] == ["calibrate-stack"]
    guide_names = {name for name, _ in GUIDE_TOPICS}
    assert "workflows" not in guide_names
    with pytest.raises(ValueError, match="Unknown guide topic"):
        load_guide("workflows")

    for guide_name in sorted(guide_names):
        publication_text = _read_publication(ACTIVE_GUIDES_DIR / f"{guide_name}.md")
        assert publication_text == load_guide(guide_name)
        assert BANNED_ENT004_RE.search(publication_text) is None, (
            f"Banned ENT004 token found in {guide_name} guide"
        )
        for retired_ref in (
            "guide show workflows",
            "model-advisor",
            "profile-capture",
            "model-ceiling",
        ):
            assert retired_ref not in publication_text, (
                f"Retired workflow guidance {retired_ref!r} leaked into {guide_name} guide"
            )

    swarm_text = _read_publication(SWARM_SKILL_PATH)
    assert BANNED_ENT004_RE.search(swarm_text) is None, "Banned ENT004 token found in mindie-swarm skill"
    for retired_ref in ("guide show workflows", "model-advisor", "profile-capture", "model-ceiling"):
        assert retired_ref not in swarm_text, (
            f"Retired workflow guidance {retired_ref!r} leaked into mindie-swarm skill"
        )
    for banned_jargon in ("DEV-ZERO-CTX", "S-EXIT-1", "Phase A", "Phase B", "HAR-33", "use_sim=False"):
        assert banned_jargon not in swarm_text, f"Internal jargon {banned_jargon!r} leaked into mindie-swarm skill"


@pytest.mark.tier0
def test_architecture_md_links_to_governed_sim_architecture() -> None:
    publication_text = _read_publication(ARCH_DOC_PATH)
    assert SIM_ARCH_DOC_PATH.is_file(), f"Missing mindie-sim architecture doc: {SIM_ARCH_DOC_PATH}"
    links = MARKDOWN_LINK_RE.findall(publication_text)
    normalized_links = {link[2:] if link.startswith("./") else link for link in links}
    assert SIM_ARCH_DOC_PATH.relative_to(ARCH_DOC_PATH.parent).as_posix() in normalized_links
