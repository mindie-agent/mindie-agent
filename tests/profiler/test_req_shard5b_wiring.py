# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU-only coverage of sealed plan ingress and direct ABI CLI cards."""

import hashlib
import json

import pytest
from mindie_agent.cli.main import main
from mindie_agent.profiler.abi.op_api_registry import inspect_op_abi
from mindie_agent.profiler.abi.token_budget import estimate_tokens
from mindie_agent.profiler.bench.campaign_runner import load_campaign_plan
from mindie_agent.profiler.bench.l0_presets import build_l0_plan
from mindie_agent.profiler.sources.errors import ProfilerUsageError

pytestmark = pytest.mark.tier1


def _checksum_line(path):
    return f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{path.name}\n"


@pytest.fixture
def sealed_plan(tmp_path):
    bundle = tmp_path / "plans"
    bundle.mkdir()
    plan = build_l0_plan(sku="Ascend950DT_9582", domains=[1], dtypes=["bf16"])
    path = bundle / "Ascend950DT_9582.bench_plan_v2.json"
    path.write_bytes(json.dumps(plan).encode())
    (bundle / "SHA256SUMS").write_text(_checksum_line(path), encoding="utf-8")
    return path, plan["plan_sha256"]


def test_run_plan_accepts_checksummed_directory_and_rejects_byte_tampering(sealed_plan, tmp_path, capsys):
    path, plan_sha = sealed_plan
    command = ["profiler", "bench", "run-plan", "--dry-run", "--campaign-dir", str(tmp_path / "campaign")]
    for source in (path.parent, path):
        assert main([*command, "--plan", str(source)]) == 0
        assert json.loads(capsys.readouterr().out)["plan_sha256"] == plan_sha

    path.write_bytes(path.read_bytes() + b"\n")
    assert main([*command, "--plan", str(path.parent)]) == 2
    assert "bench_plan_checksum_mismatch" in capsys.readouterr().err


def test_matching_manifest_still_requires_internal_plan_seal(sealed_plan):
    path, _ = sealed_plan
    plan = json.loads(path.read_bytes())
    plan["stage"] = "s1_joint"
    path.write_bytes(json.dumps(plan).encode())
    (path.parent / "SHA256SUMS").write_text(_checksum_line(path), encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match="bench_plan_sha256_mismatch"):
        load_campaign_plan(path.parent)


def test_manifest_requires_the_selected_plan_and_refuses_ambiguous_directory(sealed_plan):
    path, plan_sha = sealed_plan
    other = path.with_name("second-plan.json")
    other.write_bytes(path.read_bytes())
    manifest = path.parent / "SHA256SUMS"
    manifest.write_text(_checksum_line(other), encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match="bench_plan_checksum_missing"):
        load_campaign_plan(path)
    manifest.write_text(_checksum_line(path) + _checksum_line(other), encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match="SHA256SUMS must list one JSON plan"):
        load_campaign_plan(path.parent)
    assert load_campaign_plan(path)["plan_sha256"] == plan_sha


@pytest.mark.parametrize(("line", "error"), [
    ("invalid manifest\n", "Malformed SHA256SUMS"),
    (f"{'0' * 64}  ../plan.json\n", "bench_plan_checksum_path_invalid"),
])
def test_directory_rejects_invalid_manifest(sealed_plan, line, error):
    path, _ = sealed_plan
    (path.parent / "SHA256SUMS").write_text(line, encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match=error):
        load_campaign_plan(path.parent)


@pytest.mark.parametrize("version", [None, "9.2"])
def test_inspect_op_abi_full_is_opt_in(capsys, version):
    args = ["profiler", "inspect-op-abi", "aclnnMatmul", "--json"]
    if version is not None:
        args.extend(("--version", version))
    assert main(args) == 0
    compact = json.loads(capsys.readouterr().out)["payload"]
    assert main([*args, "--full"]) == 0
    full = json.loads(capsys.readouterr().out)["payload"]
    direct = inspect_op_abi("aclnnMatmul", cann_version=version)

    assert compact["receipt"]["token_estimate"] == estimate_tokens(compact) <= 250
    assert compact["receipt"]["within_budget"] is True
    assert full["receipt"]["token_estimate"] == estimate_tokens(full) > 250
    assert full["receipt"]["within_budget"] is False
    assert full["card"] == direct["card"]
    assert full["artifact"] == direct["artifact"]
    assert compact["card"] == {key: direct["card"][key] for key in ("api", "abi_id", "surface")}
    assert compact["identity"]["requested_version"] == version
