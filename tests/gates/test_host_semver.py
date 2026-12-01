# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Forward-compatible 8-host SemVer compatibility gates (forbids `min == max` exact pins)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from mindie_agent.core.outcome import PreconditionError
from mindie_agent.core.runtime import check_version_specifier
from mindie_agent.install.api import ALL_HOST_IDS, HostId
from mindie_agent.install.channel import parse_release_channel
from mindie_agent.install.plugins_gen import load_ssot

REPO_ROOT = Path(__file__).resolve().parents[2]
SSOT_PATH = REPO_ROOT / "plugins" / "ssot.yaml"


def _bounds_for(spec_text: str) -> tuple[Version, Version]:
    spec = SpecifierSet(spec_text)
    lowers = [Version(item.version) for item in spec if item.operator in (">=", ">")]
    uppers = [Version(item.version) for item in spec if item.operator in ("<", "<=")]
    assert lowers, f"Missing lower bound in {spec_text!r}"
    assert uppers, f"Missing upper bound in {spec_text!r}"
    return max(lowers), min(uppers)


@pytest.mark.tier0
def test_ssot_declares_all_8_hosts_including_omp_with_strict_forward_ranges() -> None:
    ssot = load_ssot(SSOT_PATH)
    assert tuple(ssot.hosts.keys()) == ALL_HOST_IDS
    assert "omp" in ssot.hosts

    for hid in ALL_HOST_IDS:
        spec_text = ssot.hosts[hid].semver_range
        low, high = _bounds_for(spec_text)
        assert low < high, f"{hid} violates strict min < max: {spec_text!r}"
        assert high.major > low.major, (
            f"{hid} upper bound {high} must leave forward headroom above {low} ({spec_text!r})"
        )


@pytest.mark.tier0
@pytest.mark.parametrize("host_id", ALL_HOST_IDS)
def test_host_semver_forward_compatibility_synthetic_and_rc_versions(host_id: HostId) -> None:
    ssot = load_ssot(SSOT_PATH)
    spec_text = ssot.hosts[host_id].semver_range
    low, high = _bounds_for(spec_text)

    # 1. Lower bound itself is accepted.
    assert check_version_specifier(str(low), spec_text, forbid_exact_pin=True) is True

    # 2. Synthetic future minor & patch releases inside the open forward window are accepted.
    future_minor = f"{low.major}.{low.minor + 50}.0"
    future_patch = f"{low.major}.{low.minor}.{low.micro + 99}"
    next_minor_before_cap = f"{high.major - 1}.99.9"
    assert check_version_specifier(future_minor, spec_text, forbid_exact_pin=True) is True
    assert check_version_specifier(future_patch, spec_text, forbid_exact_pin=True) is True
    assert check_version_specifier(next_minor_before_cap, spec_text, forbid_exact_pin=True) is True

    # 3. Synthetic future RC prerelease inside the range satisfies prerelease-aware SpecifierSet.
    rc_ver = Version(f"{low.major}.{low.minor + 1}.0rc1")
    assert SpecifierSet(spec_text, prereleases=True).contains(rc_ver) is True

    # 4. Upper bound and versions above it are rejected.
    assert check_version_specifier(str(high), spec_text, forbid_exact_pin=True) is False
    assert check_version_specifier(f"{high.major + 1}.0.0", spec_text, forbid_exact_pin=True) is False

    # 5. Version strictly below minimum is rejected.
    below_min = "0.0.1" if low > Version("0.0.1") else "0.0.0"
    assert check_version_specifier(below_min, spec_text, forbid_exact_pin=True) is False


@pytest.mark.tier0
@pytest.mark.parametrize(
    "bad_spec",
    [
        "==0.2.0",
        "===1.0.0",
        ">=1.0.0,<=1.0.0",
        ">=0.1.0,<=0.1.0",
        ">=2.0.0,<1.0.0",
        ">=0.1.0",
        "<3.0.0",
        "",
    ],
)
def test_exact_pin_and_min_eq_max_forbidden_in_ssot_and_runtime(
    bad_spec: str,
    tmp_path: Path,
) -> None:
    if bad_spec in ("==0.2.0", "===1.0.0", ">=1.0.0,<=1.0.0", ">=0.1.0,<=0.1.0", ""):
        with pytest.raises(ValueError):
            check_version_specifier("1.0.0", bad_spec, forbid_exact_pin=True)

    raw = yaml.safe_load(SSOT_PATH.read_text(encoding="utf-8"))
    raw["hosts"]["omp"]["semver_range"] = bad_spec
    mutated = tmp_path / "bad_ssot.yaml"
    mutated.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    with pytest.raises(PreconditionError) as exc_info:
        load_ssot(mutated)
    assert exc_info.value.error_code == "INVALID_HOST_SEMVER"


@pytest.mark.tier0
def test_ssot_missing_omp_rejected_and_channel_compat_aligned(tmp_path: Path) -> None:
    raw = yaml.safe_load(SSOT_PATH.read_text(encoding="utf-8"))
    del raw["hosts"]["omp"]
    missing_omp = tmp_path / "missing_omp.yaml"
    missing_omp.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(PreconditionError) as exc_info:
        load_ssot(missing_omp)
    assert exc_info.value.error_code == "SSOT_HOSTS_MISMATCH"

    # Cross-check: SSOT 8-host host_compat & single-repo GitCode origin pass release-channel.json contract cleanly.
    ssot = load_ssot(SSOT_PATH)
    assert ssot.package.homepage == "https://gitcode.com/Ascend/MindIE-Agent"
    assert ssot.package.repository == "https://gitcode.com/Ascend/MindIE-Agent"
    ver = ssot.package.version
    tag = f"v{ver}"
    channel_doc = {
        "schema": "mindie-release-channel/1",
        "version": ver,
        "revision": 1,
        "published_at": "2026-12-01T00:00:00Z",
        "package": {
            "wheelhouse_url": f"https://gitcode.com/Ascend/MindIE-Agent/releases/download/{tag}/mindie-agent-{ver}-wheelhouse.tar.gz",
            "wheelhouse_sha256": "a" * 64,
            "wheelhouse_bytes": 4_800_000,
            "sha256sums_url": f"https://gitcode.com/Ascend/MindIE-Agent/releases/download/{tag}/SHA256SUMS",
        },
        "corpora": {
            "repo": "Ascend/MindIE-Agent",
            "snapshot_tag": tag,
            "bundle_url": f"https://gitcode.com/Ascend/MindIE-Agent/releases/download/{tag}/mindie-corpora-{ver}.tar.gz",
            "bundle_sha256": "b" * 64,
            "bundle_bytes": 1_200_000,
        },
        "host_compat": ssot.host_compat_map(),
    }
    parsed = parse_release_channel(json.dumps(channel_doc))
    assert parsed.host_compat_map() == ssot.host_compat_map()
