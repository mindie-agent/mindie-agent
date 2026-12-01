# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified AscendOpAbiRegistry v3 CI integrity & paging contracts (PROF-G1).

[Role]
  Enforce the single-source ``mindie-op-abi-registry/3`` invariants across
  ``data/ascend_op_abi_registry.json``, ``op_api_registry``, ``op_api_paging``,
  ``cli_advisor``, ``repro_preconditions``, and ``bench abi --export-builders``.

[Invariants]
  * ``mindie_profiler/data/ascend_op_abi_registry.json`` is the sole operator
    ABI/builder catalog JSON anywhere in ``mindie_profiler/`` and declares
    ``schema == "mindie-op-abi-registry/3"``.
  * 100% of ``CANONICAL_BUILDERS`` (107) and ``BUILDER_SPECS`` (128) in
    ``mindie_profiler/bench/operators.py`` exist in the v3 registry with
    exact metadata parity.
  * ``inspect-op-abi`` paging (``--list``, ``--family``, ``--span A:B``,
    ``--page N``) is deterministic, strictly ``<= 250`` tokens, and carries
    zero MCP symbols.
  * ``bench abi --export-builders`` projects from the unified v3 registry,
    emitting ``schema == "mindie-bench-builders/1"``,
    ``registry_schema == "mindie-op-abi-registry/3"``, a valid ``builders``
    list, and ``builders_by_id`` keyed parity under the 256 KiB ceiling.
  * ``lookup_by_abi_id`` and ``resolve_repro_recipe`` resolve both C-ABI
    ``sha256:...`` and bench ``builder.<id>`` entries cleanly without prefix
    matching.

[Timeouts & Locks]
  Pure in-memory & isolated-import verification (<1s); no NPU or network I/O.

[Side-Effect Policy]
  Read-only; temporary files (if any) stay under ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from mindie_agent.profiler.__main__ import main as profiler_main
from mindie_agent.profiler.abi import op_api_paging, op_api_registry as registry
from mindie_agent.profiler.cli import advisor as cli_advisor
from mindie_agent.profiler.repro import repro_op
from mindie_agent.profiler.sources.events import ProfilerUsageError
from mindie_agent.profiler.bench import abi as bench_abi, operators as bench_operators
from mindie_agent.profiler.repro.repro_preconditions import (
    SUPPORTED_PRECONDITION_KINDS,
    declared_precondition_kinds,
)
from mindie_agent.profiler.abi.token_budget import estimate_tokens

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "mindie_agent" / "profiler"
REGISTRY_FILE = PKG_ROOT / "data" / "ascend_op_abi_registry.json"


def _approx_wire_tokens(text: str) -> int:
    return max((len(text.encode("utf-8")) + 3) // 4, len(text.split()))


def test_v3_registry_schema_and_single_json_ssot():
    assert REGISTRY_FILE.is_file()
    assert registry.registry_path() == REGISTRY_FILE
    assert not (PKG_ROOT / "op_api_catalog.json").exists()

    doc = registry.load_catalog()
    assert doc["schema"] == "mindie-op-abi-registry/3"
    assert registry.CATALOG_SCHEMA == "mindie-op-abi-registry/3"
    assert registry.REGISTRY_SCHEMA == "mindie-op-abi-registry/3"
    assert len(doc["operators"]) == 53
    assert len(doc["builders"]) == 128

    # Zero second operator catalog JSON files anywhere in mindie_profiler/
    catalog_like_files: list[Path] = []
    for json_path in sorted(PKG_ROOT.rglob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            continue
        schema = str(payload.get("schema") or "")
        is_op_catalog = (
            "op-api-catalog" in schema
            or "op-abi-registry" in schema
            or (isinstance(payload.get("operators"), dict) and "c_abi_slots" in json_path.read_text(encoding="utf-8"))
        )
        if is_op_catalog:
            catalog_like_files.append(json_path)
    assert catalog_like_files == [REGISTRY_FILE]


def test_100_percent_canonical_builders_and_specs_parity():
    doc = registry.load_catalog()
    reg_builders = doc["builders"]

    # 100% of CANONICAL_BUILDERS present and flagged canonical
    missing_canonical = sorted(set(bench_operators.CANONICAL_BUILDERS) - set(reg_builders))
    assert missing_canonical == []
    reg_canonical = {name for name, item in reg_builders.items() if item.get("canonical")}
    assert reg_canonical == set(bench_operators.CANONICAL_BUILDERS)
    assert len(reg_canonical) == 107
    assert set(registry.builder_names(canonical_only=True)) == set(bench_operators.CANONICAL_BUILDERS)

    # 100% of BUILDER_SPECS present with exact metadata parity
    assert set(reg_builders) == set(bench_operators.BUILDER_SPECS)
    assert set(registry.builder_names()) == set(bench_operators.BUILDER_SPECS)
    for name, spec in bench_operators.BUILDER_SPECS.items():
        reg_item = reg_builders[name]
        spec_dict = spec.to_catalog_entry()
        for key in (
            "builder_id",
            "backend_kind",
            "upstream_abi",
            "candidates",
            "extra_modules",
            "supported_archs",
            "supported_dtypes",
            "supports_cold_ring",
            "supports_aclgraph",
        ):
            assert reg_item[key] == spec_dict[key], (name, key)
        assert reg_item["surface"] in registry.SURFACES
        assert reg_item["abi_id"] == f"builder.{name}"


def test_inspect_op_abi_paging_bounds_and_zero_mcp(capsys):
    # Zero MCP surface in op_api_registry and op_api_paging
    for mod in (registry, op_api_paging):
        for forbidden in ("MCP_TOOL_SPECS", "call_mcp_tool", "MCP_TOKEN_LIMIT"):
            assert not hasattr(mod, forbidden), (mod.__name__, forbidden)

    # CLI --list --page 1 defaults to 25 items/page & deterministic repeatability
    assert profiler_main(["inspect-op-abi", "--list", "--page", "1"]) == 0
    raw_p1 = capsys.readouterr().out
    page1 = json.loads(raw_p1)
    assert page1["schema"] == "mindie-op-abi-registry/3"
    assert page1["page"] == 1
    assert page1["page_size"] == 25
    assert page1["pages"] == 8
    assert page1["total"] == 181
    assert len(page1["items"]) == 25
    assert page1["next_page"] == 2
    assert page1["receipt"]["within_budget"] is True

    assert profiler_main(["inspect-op-abi", "--list", "--page", "1"]) == 0
    assert capsys.readouterr().out == raw_p1

    # Explicit --page-size 50 slices cleanly and rejects non-positive sizes
    assert profiler_main(["inspect-op-abi", "--list", "--page", "1", "--page-size", "50"]) == 0
    page_50 = json.loads(capsys.readouterr().out)
    assert page_50["page_size"] == 50
    assert page_50["pages"] == 4
    assert len(page_50["items"]) == 50
    assert profiler_main(["inspect-op-abi", "--list", "--page", "1", "--page-size", "0"]) == 2
    capsys.readouterr()

    # CLI --family filtering respects page_size across pages
    assert profiler_main(["inspect-op-abi", "--list", "--family", "attention", "--page", "1"]) == 0
    raw_fam = capsys.readouterr().out
    fam_page = json.loads(raw_fam)
    assert fam_page["family"] == "attention"
    assert fam_page["total"] == 41  # 20 C-ABI attention ops + 21 attention builders
    assert fam_page["pages"] == 2
    assert len(fam_page["items"]) == 25
    assert fam_page["next_page"] == 2
    assert all(item["family"] == "attention" for item in fam_page["items"])

    # CLI --span A:B byte-offset pagination stays <=250 tok and traverses all 180 entries
    assert profiler_main(["inspect-op-abi", "--span", "0:800"]) == 0
    raw_span = capsys.readouterr().out
    span_obj = json.loads(raw_span)
    assert span_obj["schema"] == "mindie-op-abi-registry/3"
    assert span_obj["span"][0] == 0
    assert span_obj["span"][1] > 0
    assert span_obj["next_offset"] == span_obj["span"][1]
    assert span_obj["receipt"]["within_budget"] is True
    assert estimate_tokens(span_obj) <= 250
    assert _approx_wire_tokens(raw_span) <= 250

    # Full deterministic span walk covers all 180 unique entries
    offset = 0
    seen_pairs: list[tuple[str, str]] = []
    while True:
        chunk = registry.inspect_op_abi_span(f"{offset}:{offset + 800}")
        assert estimate_tokens(chunk) <= 250
        assert chunk["receipt"]["within_budget"] is True
        seen_pairs.extend((item["kind"], item["op"]) for item in chunk["items"])
        if chunk["next_offset"] is None:
            break
        assert chunk["next_offset"] > offset
        offset = chunk["next_offset"]
    assert len(seen_pairs) == 181
    assert len(set(seen_pairs)) == 181

    # Single-entry --page 0 and exact entry --span also stay <=250 tok
    assert profiler_main(["inspect-op-abi", "aclnnPagedAttention", "--page", "0"]) == 0
    raw_entry_p0 = capsys.readouterr().out
    entry_p0 = json.loads(raw_entry_p0)
    assert entry_p0["page"] == 0
    assert entry_p0["receipt"]["within_budget"] is True
    assert estimate_tokens(entry_p0) <= 250

    exact_span = entry_p0["artifact"]["span"]
    assert profiler_main(["inspect-op-abi", "--span", f"{exact_span[0]}:{exact_span[1]}", "--page", "0"]) == 0
    assert json.loads(capsys.readouterr().out) == entry_p0

    # Invalid span / page fail closed with exit code 2
    assert profiler_main(["inspect-op-abi", "--span", "bad-span"]) == 2
    capsys.readouterr()
    assert profiler_main(["inspect-op-abi", "--list", "--page", "0"]) == 2
    capsys.readouterr()


def test_bench_abi_export_builders_contract_and_abi_id_repro_lookup(capsys):
    assert bench_abi.main(["--export-builders"]) == 0
    raw = capsys.readouterr().out
    exported = json.loads(raw)

    assert exported["schema"] == "mindie-bench-builders/1"
    assert exported["registry_schema"] == "mindie-op-abi-registry/3"
    assert exported["builder_count"] == 128
    assert exported["canonical_builder_count"] == 107
    assert isinstance(exported["builders"], list)
    assert len(exported["builders"]) == 128
    assert isinstance(exported["builders_by_id"], dict)
    assert len(exported["builders_by_id"]) == 128

    compact_bytes = len(json.dumps(exported, separators=(",", ":")).encode("utf-8"))
    assert compact_bytes < 256 * 1024

    for item in exported["builders"]:
        assert isinstance(item["op_name"], str) and item["op_name"].strip()
        assert isinstance(item["abi_id"], str) and item["abi_id"].strip()
        assert item["surface"] in registry.SURFACES
        assert isinstance(item["supports_cold_ring"], bool)
        assert exported["builders_by_id"][item["builder_id"]] == item

    # Repro recipe lookup works by abi_id for C-ABI operators AND builders (including alias-colliding IDs)
    paged_entry = registry.catalog_entry("aclnnPagedAttention")
    assert paged_entry is not None
    paged_abi = paged_entry["abi_id"]
    resolved_op = registry.resolve_repro_recipe(paged_abi)
    assert resolved_op is not None
    assert resolved_op["kind"] == "operator"
    assert resolved_op["name"] == "aclnnPagedAttention"
    assert resolved_op["abi_id"] == paged_abi
    assert resolved_op["repro_recipe"]["status"] == "ready"

    resolved_builder = registry.resolve_repro_recipe("builder.grouped_matmul")
    assert resolved_builder is not None
    assert resolved_builder["kind"] == "builder"
    assert resolved_builder["builder_id"] == "grouped_matmul"
    assert resolved_builder["catalog_operator"] == "aclnnGroupedMatmulV4"
    assert resolved_builder["catalog_repro_recipe"]["status"] == "ready"
    assert resolved_builder["supports_cold_ring"] is True

    # Alias-colliding builder abi_id resolves directly to the builder card without alias hijacking
    matmul_builder_card = registry.inspect_op_abi("builder.matmul")
    assert matmul_builder_card["card"]["builder_id"] == "matmul"
    assert matmul_builder_card["card"]["abi_id"] == "builder.matmul"
    assert matmul_builder_card["card"]["catalog_operator"] == "aclnnMatmul"

    # Unknown / prefix-only selectors still fail closed
    assert registry.lookup_by_abi_id("builder.does_not_exist") is None
    assert registry.resolve_repro_recipe("aclnnMatmulBogusV999") is None


def test_advisor_preconditions_and_dev_zero_ctx_isolation():
    doc = cli_advisor.doctor_report()
    assert doc["status"] == "ok"
    cat = doc["op_api_catalog"]
    assert cat["present"] is True
    assert cat["schema"] == "mindie-op-abi-registry/3"
    assert cat["operator_count"] == 53
    assert cat["builder_count"] == 128
    assert cat["canonical_builder_count"] == 107

    declared = declared_precondition_kinds()
    assert declared
    assert declared <= SUPPORTED_PRECONDITION_KINDS

    probe = (
        f"import json, sys; sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from mindie_agent.profiler.abi import op_api_registry, op_api_paging\n"
        "from mindie_agent.profiler.cli import advisor\n"
        "from mindie_agent.profiler.repro import repro_preconditions\n"
        "from mindie_agent.profiler.bench import operators\n"
        "exp = operators.export_builder_catalog()\n"
        "pg = op_api_registry.inspect_op_abi_list(page=1)\n"
        "assert exp['registry_schema'] == 'mindie-op-abi-registry/3'\n"
        "assert pg['receipt']['within_budget'] is True\n"
        "leaked = sorted(m for m in ('torch', 'torch_npu', 'mindie_agent.sim') if m in sys.modules)\n"
        "print(json.dumps({'leaked': leaked}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert json.loads(proc.stdout)["leaked"] == []


def test_repro_op_abi_id_lookup_and_repro_recipe_resolution(capsys):
    rope_entry = registry.catalog_entry("aclnnApplyRotaryPosEmbV2")
    assert rope_entry is not None
    rope_abi_id = rope_entry["abi_id"]

    # 1. Direct programmatic lookup by C-ABI abi_id and builder abi_id
    resolved_op = repro_op.resolve_repro_entry_by_abi_id(rope_abi_id)
    assert resolved_op["kind"] == "operator"
    assert resolved_op["name"] == "aclnnApplyRotaryPosEmbV2"
    assert resolved_op["abi_id"] == rope_abi_id
    assert resolved_op["repro_recipe"]["status"] == "ready"

    resolved_builder = repro_op.resolve_repro_entry_by_abi_id("builder.grouped_matmul")
    assert resolved_builder["kind"] == "builder"
    assert resolved_builder["abi_id"] == "builder.grouped_matmul"
    assert resolved_builder["catalog_operator"] == "aclnnGroupedMatmulV4"
    assert resolved_builder["catalog_repro_recipe"]["status"] == "ready"

    with pytest.raises(ProfilerUsageError, match="unknown_abi_id"):
        repro_op.resolve_repro_entry_by_abi_id("sha256:0000000000000000")

    # 2. CLI `repro-op --abi-id <id>` returns repro_recipe from unified v3 registry and fails closed on unknown
    assert profiler_main(["repro-op", "--abi-id", rope_abi_id]) == 0
    cli_op = json.loads(capsys.readouterr().out)
    assert cli_op["abi_id"] == rope_abi_id
    assert cli_op["name"] == "aclnnApplyRotaryPosEmbV2"
    assert cli_op["repro_recipe"]["call"] == rope_entry["repro_recipe"]["call"]

    assert profiler_main(["repro-op", "--abi-id", "builder.grouped_matmul"]) == 0
    cli_builder = json.loads(capsys.readouterr().out)
    assert cli_builder["abi_id"] == "builder.grouped_matmul"
    assert cli_builder["catalog_operator"] == "aclnnGroupedMatmulV4"
    assert cli_builder["catalog_repro_recipe"]["status"] == "ready"

    assert profiler_main(["repro-op", "--abi-id", "builder.does_not_exist"]) == 2
    assert "unknown_abi_id" in capsys.readouterr().err

    # 3. Raw occurrence row keyed ONLY by abi_id resolves through lookup_by_abi_id and emits runnable repro.py
    raw_by_abi = {
        "abi_id": rope_abi_id,
        "cann_version": "9.0",
        "input_shapes": ["[4,8,128]"] * 4,
        "input_names": ["query_ref", "key_ref", "cos", "sin"],
        "input_dtypes": ["BF16"] * 4,
        "input_formats": ["ND"] * 4,
        "attrs": {"layout": 1, "rotary_mode": "half"},
    }
    generated = repro_op.generate_single_op_reproducer(raw_by_abi)
    assert generated["status"] == "ready"
    assert generated["syntax_ok"] is True
    assert generated["api"] == "aclnnApplyRotaryPosEmbV2"
    assert generated["manifest"]["catalog_abi_id"] == rope_abi_id

    # 4. Compact binding without embedded `repro` resolves `repro_recipe` via resolve_repro_recipe(catalog_abi_id)
    bound = registry.bind_captured_occurrence(
        {**raw_by_abi, "op_type": "aclnnApplyRotaryPosEmbV2"}
    )
    compact_bound = {**bound, "repro": {}}
    from_registry_recipe = repro_op.generate_single_op_reproducer(compact_bound)
    assert from_registry_recipe["status"] == "ready"
    assert from_registry_recipe["api"] == "aclnnApplyRotaryPosEmbV2"

    # 5. Explicit op_type paired with mismatched abi_id still fails closed (no silent override)
    with pytest.raises(ProfilerUsageError):
        repro_op.generate_single_op_reproducer(
            {**raw_by_abi, "op_type": "aclnnApplyRotaryPosEmbV2", "abi_id": "sha256:deadbeef"}
        )


def test_rc4_unique_abi_ids_and_duplicate_rejection(tmp_path):
    doc = registry.load_catalog()
    hc_ids = {}
    for op_name in ("HcPre", "HcPost", "AttnResFwd"):
        abi_id = doc["operators"][op_name]["abi_id"]
        hc_ids[op_name] = abi_id
        resolved = registry.lookup_by_abi_id(abi_id)
        assert resolved is not None
        assert resolved["kind"] == "operator"
        assert resolved["name"] == op_name
    assert len(set(hc_ids.values())) == 3

    # All 181 operator + builder abi_ids are globally unique
    all_ids = [e["abi_id"].lower() for e in doc["operators"].values()] + [
        e["abi_id"].lower() for e in doc["builders"].values()
    ]
    assert len(all_ids) == 181
    assert len(set(all_ids)) == 181

    # Duplicate abi_id in a registry file fails closed in both load_catalog and lookup_by_abi_id
    dup_doc = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    dup_doc["operators"]["HcPost"]["abi_id"] = dup_doc["operators"]["HcPre"]["abi_id"]
    dup_doc["builders"]["hc_post"]["catalog_abi_id"] = dup_doc["operators"]["HcPre"]["abi_id"]
    dup_path = tmp_path / "dup_registry.json"
    dup_path.write_text(json.dumps(dup_doc), encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match="duplicate abi_id"):
        registry.load_catalog(dup_path)
    with pytest.raises(ProfilerUsageError, match="duplicate abi_id"):
        registry.lookup_by_abi_id(dup_doc["operators"]["HcPre"]["abi_id"], path=dup_path)

    # Duplicate across operator and builder also fails closed
    cross_doc = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    cross_doc["builders"]["rms_norm"]["abi_id"] = cross_doc["operators"]["aclnnRmsNorm"]["abi_id"]
    cross_path = tmp_path / "cross_dup_registry.json"
    cross_path.write_text(json.dumps(cross_doc), encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match="duplicate abi_id"):
        registry.load_catalog(cross_path)


def test_rc4_cann_version_gating_repro_commands_and_ssot_dispatch(capsys, tmp_path):
    import ast
    import shlex

    # (b) resolve_repro_recipe and repro-op --abi-id enforce cann_version gating matching inspect-op-abi
    fa_abi = registry.catalog_entry("aclnnFlashAttentionVarLenScore")["abi_id"]
    assert profiler_main(["inspect-op-abi", "--op", "aclnnFlashAttentionVarLenScore", "--version", "9.0"]) == 2
    capsys.readouterr()
    assert profiler_main(["repro-op", "--abi-id", fa_abi, "--version", "9.0", "--dry-run"]) == 2
    assert "not declared for CANN 9.0" in capsys.readouterr().err
    assert profiler_main(["repro-op", "--abi-id", fa_abi, "--version", "8.0", "--dry-run"]) == 0
    capsys.readouterr()

    # Builder linked to CANN 9.2-only operator also gates on --version
    assert profiler_main(["repro-op", "--abi-id", "builder.mc2_dispatch_v3", "--version", "9.0", "--dry-run"]) == 2
    capsys.readouterr()
    assert profiler_main(["repro-op", "--abi-id", "builder.mc2_dispatch_v3", "--version", "9.2", "--dry-run"]) == 0
    capsys.readouterr()

    # Synthetic CANN 9.3-only operator fails on --version 9.0 and succeeds on --version 9.3
    custom_doc = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    custom_doc["operators"]["aclnnMatmul"]["cann_versions"] = ["9.3"]
    custom_path = tmp_path / "cann93_only.json"
    custom_path.write_text(json.dumps(custom_doc), encoding="utf-8")
    mm_abi = custom_doc["operators"]["aclnnMatmul"]["abi_id"]
    with pytest.raises(ProfilerUsageError, match="not declared for CANN 9.0"):
        registry.resolve_repro_recipe(mm_abi, cann_version="9.0", path=custom_path)
    ok_93 = registry.resolve_repro_recipe(mm_abi, cann_version="9.3", path=custom_path)
    assert ok_93 is not None and ok_93["name"] == "aclnnMatmul"

    # (c) All 127 builder repro_recipe.command strings use --abi-id and execute with --dry-run -> exit 0
    doc = registry.load_catalog()
    for b_id, b_entry in sorted(doc["builders"].items()):
        cmd = b_entry["repro_recipe"]["command"]
        assert f"--abi-id builder.{b_id}" in cmd, (b_id, cmd)
        assert "--row " not in cmd, (b_id, cmd)
        argv = shlex.split(cmd)[1:] + ["--dry-run"]
        assert profiler_main(argv) == 0, (b_id, cmd)
        out = json.loads(capsys.readouterr().out)
        assert out["abi_id"] == f"builder.{b_id}"

    # (d) Rule #0 SSOT: duplicate override tables deleted, zero placeholder upstream_abis, 100% strict dispatch parity
    for deleted_attr in ("_default_spec", "_NON_CANN_BACKEND_OVERRIDES", "_BUILDER_CANDIDATE_OVERRIDES"):
        assert not hasattr(bench_operators, deleted_attr), deleted_attr
    exported_by_id = bench_operators.export_builder_catalog()["builders_by_id"]
    for b_id, item in exported_by_id.items():
        assert not item["upstream_abi"].startswith(("aclnn_", "hccl_")), (b_id, item["upstream_abi"])
    ops_tree = ast.parse((PKG_ROOT / "bench" / "operators.py").read_text(encoding="utf-8"))
    checked_branches = 0
    for node in ast.walk(ops_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_builder_strict":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and sub.value is not None:
                    tuples = []
                    if isinstance(sub.value, ast.Tuple) and len(sub.value.elts) == 2:
                        tuples.append(sub.value)
                    elif isinstance(sub.value, ast.IfExp):
                        for branch in (sub.value.body, sub.value.orelse):
                            if isinstance(branch, ast.Tuple) and len(branch.elts) == 2:
                                tuples.append(branch)
                    for tup in tuples:
                        b_node, a_node = tup.elts
                        if isinstance(b_node, ast.Constant) and b_node.value == "graph_boundary":
                            continue
                        assert isinstance(b_node, ast.Constant) and isinstance(a_node, ast.Constant), (
                            f"non-constant resolve_builder_strict return at line {sub.lineno}: {ast.unparse(tup)}"
                        )
                        checked_branches += 1
                        assert exported_by_id[b_node.value]["upstream_abi"] == a_node.value, (
                            b_node.value, exported_by_id[b_node.value]["upstream_abi"], a_node.value,
                        )
    assert checked_branches >= 100


def test_rc4_r2_hc_attnres_contracts_mhc_abi_parity_and_version_gating(capsys, tmp_path):
    # 1. Genuine HcPre, HcPost, AttnResFwd c_abi_slots (never copy-pasted RmsNorm placeholders)
    rmsnorm_params = ["x", "gamma", "residual", "y", "epsilon"]

    hc_pre = registry.resolve_repro_recipe("HcPre")
    assert hc_pre is not None
    hc_pre_slots = hc_pre["c_abi_slots"]
    hc_pre_names = [p["name"] for p in hc_pre_slots["parameters"]]
    assert hc_pre_names != rmsnorm_params
    assert hc_pre_slots["input_slots"] == ["x", "hc_fn", "hc_scale", "hc_base", "pre_mix"]
    assert hc_pre_slots["attr_slots"] == ["hc_mult", "hc_sinkhorn_iters", "norm_eps", "hc_eps"]
    assert hc_pre_slots["output_slots"] == ["y", "post", "comb_frag", "pre"]
    assert hc_pre_slots["returns"] == 4
    assert [p["name"] for p in hc_pre_slots["parameters"] if p["mutable"]] == ["y", "post", "comb_frag", "pre"]
    assert next(p for p in hc_pre_slots["parameters"] if p["name"] == "pre_mix")["optional"] is True

    hc_post = registry.resolve_repro_recipe("HcPost")
    assert hc_post is not None
    hc_post_slots = hc_post["c_abi_slots"]
    hc_post_names = [p["name"] for p in hc_post_slots["parameters"]]
    assert hc_post_names != rmsnorm_params
    assert "gamma" not in hc_post_names and "epsilon" not in hc_post_names
    assert hc_post_slots["input_slots"] == ["x", "residual", "post", "comb"]
    assert hc_post_slots["output_slots"] == ["y"]
    assert hc_post_slots["attr_slots"] == []
    assert hc_post_slots["returns"] == 1
    assert [p["name"] for p in hc_post_slots["parameters"] if p["mutable"]] == ["y"]

    attn_res = registry.resolve_repro_recipe("AttnResFwd")
    assert attn_res is not None
    attn_res_slots = attn_res["c_abi_slots"]
    attn_res_names = [p["name"] for p in attn_res_slots["parameters"]]
    assert attn_res_names != rmsnorm_params
    assert attn_res_slots["input_slots"] == [
        "prefix_sum", "addend", "block_residual", "proj_weight", "norm_weight", "output_norm_weight",
    ]
    assert attn_res_slots["attr_slots"] == [
        "norm_eps", "num_valid_blocks", "output_norm_eps", "block_write_idx",
        "return_materialized", "mix", "optimize_prefill",
    ]
    assert len(attn_res_slots["input_slots"]) + len(attn_res_slots["attr_slots"]) == 13
    assert attn_res_slots["output_slots"] == ["hidden_states", "prefix_out", "materialized"]
    assert attn_res_slots["returns"] == 3
    assert next(p for p in attn_res_slots["parameters"] if p["name"] == "block_residual")["mutable"] is True
    assert attn_res["repro_recipe"]["mutable_aliases"] == ["block_residual"]

    # attn_res_prefix & mHC builder candidates match operators_recurrent_mhc.py
    attn_spec = bench_operators.BUILDER_SPECS["attn_res_prefix"]
    assert attn_spec.candidates == ("npu_attn_res_fwd", "attn_res_fwd", "attn_res_prefix")
    assert "npu_hc_pre_v2" in bench_operators.BUILDER_SPECS["hc_pre"].candidates
    assert "npu_hc_post" in bench_operators.BUILDER_SPECS["hc_post"].candidates
    assert "hc_gate_mix" in bench_operators.BUILDER_SPECS["mhc_stream_mix"].candidates

    # Paging stays <= 250 tokens on the expanded HcPre/HcPost/AttnResFwd entries
    for op_name in ("HcPre", "HcPost", "AttnResFwd"):
        assert profiler_main(["inspect-op-abi", op_name, "--page", "0"]) == 0
        page0 = json.loads(capsys.readouterr().out)
        assert page0["receipt"]["within_budget"] is True
        assert estimate_tokens(page0) <= 250

    # 2. Zero dynamic mhc_stream_mix ABI drift in resolve_builder_strict
    for recipe in ("hc_gate_mix", "hc_combine", "stream_mix"):
        b_id, abi = bench_operators.resolve_builder_strict("mhc", recipe, "")
        assert b_id == "mhc_stream_mix"
        assert abi == bench_operators.BUILDER_SPECS[b_id].upstream_abi == "mhc_hc_combine_kernel"

    # 3. --version gating enforced BEFORE span_page on --page and exact --span
    fa_op = "aclnnFlashAttentionVarLenScore"
    assert profiler_main(["inspect-op-abi", fa_op, "--version", "9.0"]) == 2
    capsys.readouterr()
    assert profiler_main(["inspect-op-abi", fa_op, "--version", "9.0", "--page", "0"]) == 2
    assert "not declared for CANN 9.0" in capsys.readouterr().err
    assert profiler_main(["inspect-op-abi", fa_op, "--version", "8.0", "--page", "0"]) == 0
    fa_p0 = json.loads(capsys.readouterr().out)
    assert fa_p0["receipt"]["within_budget"] is True
    assert estimate_tokens(fa_p0) <= 250
    fa_span = fa_p0["artifact"]["span"]
    assert profiler_main(["inspect-op-abi", "--span", f"{fa_span[0]}:{fa_span[1]}", "--version", "9.0", "--page", "0"]) == 2
    capsys.readouterr()
    assert profiler_main(["inspect-op-abi", "--span", f"{fa_span[0]}:{fa_span[1]}", "--version", "8.0", "--page", "0"]) == 0
    capsys.readouterr()
    assert profiler_main(["inspect-op-abi", "builder.mc2_dispatch_v3", "--version", "9.0", "--page", "0"]) == 2
    capsys.readouterr()
    assert profiler_main(["inspect-op-abi", "builder.mc2_dispatch_v3", "--version", "9.2", "--page", "0"]) == 0
    capsys.readouterr()

    # 4. Unlinked builders reject undeclared CANN versions across repro-op and inspect-op-abi
    assert profiler_main(["repro-op", "--abi-id", "builder.silu_mul", "--version", "7.0"]) == 2
    assert "not declared for CANN 7.0" in capsys.readouterr().err
    assert profiler_main(["repro-op", "--abi-id", "builder.silu_mul", "--version", "9.0"]) == 0
    assert json.loads(capsys.readouterr().out)["abi_id"] == "builder.silu_mul"
    assert profiler_main(["inspect-op-abi", "builder.silu_mul", "--version", "7.0"]) == 2
    capsys.readouterr()
    assert profiler_main(["inspect-op-abi", "builder.silu_mul", "--version", "7.0", "--page", "0"]) == 2
    capsys.readouterr()
    assert profiler_main(["inspect-op-abi", "builder.silu_mul", "--version", "9.0"]) == 0
    silu_card = json.loads(capsys.readouterr().out)
    assert silu_card["identity"]["version_supported"] is True

    # Unlinked builder declaring its own subset of cann_versions is also enforced
    custom_doc = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    custom_doc["builders"]["silu_mul"]["cann_versions"] = ["9.2"]
    custom_path = tmp_path / "builder_v92.json"
    custom_path.write_text(json.dumps(custom_doc), encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match="not declared for CANN 9.0"):
        registry.resolve_repro_recipe("builder.silu_mul", cann_version="9.0", path=custom_path)
    with pytest.raises(ProfilerUsageError, match="not declared for CANN 9.0"):
        registry.inspect_op_abi("builder.silu_mul", cann_version="9.0", path=custom_path)
    ok_b92 = registry.resolve_repro_recipe("builder.silu_mul", cann_version="9.2", path=custom_path)
    assert ok_b92 is not None and ok_b92["abi_id"] == "builder.silu_mul"


def test_rc15_zero_width_span_returns_empty_and_nonempty_rounds_whole_record(capsys):
    for expr, expected_span in (("0:0", [0, 0]), ("50:50", [50, 50])):
        assert profiler_main(["inspect-op-abi", "--span", expr]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["span"] == expected_span
        assert payload["items"] == []
        assert payload["receipt"]["within_budget"] is True

    assert profiler_main(["inspect-op-abi", "--span", "0:10"]) == 0
    nonempty = json.loads(capsys.readouterr().out)
    assert nonempty["span"][0] == 0 and nonempty["span"][1] > 10
    assert len(nonempty["items"]) == 1


@pytest.mark.parametrize("release", ["8.2", "9.0", "9.2", "9.3"])
def test_w12_zero_patch_version_matches_registry_and_builder(release):
    patch_release = f"{release}.0"
    selector = "builder.fused_recurrent_kda"
    assert registry.inspect_op_abi(selector, cann_version=patch_release)["identity"] == {
        "match": "builder",
        "source_sha256": [],
        "requested_version": patch_release,
        "version_supported": True,
    }
    assert registry.resolve_repro_recipe(selector, cann_version=patch_release)["abi_id"] == selector
    assert registry.catalog_operator("HcPre", cann_version=patch_release)["version_supported"]
    assert registry.inspect_op_abi_list(cann_version=patch_release) == registry.inspect_op_abi_list(
        cann_version=release
    )


def test_w12_cann_version_mismatches_preserve_requested_version():
    op = "aclnnFlashAttentionVarLenScore"
    assert registry.catalog_operator(op, cann_version="8.0.0")["version_supported"]
    with pytest.raises(ProfilerUsageError) as mismatch:
        registry.inspect_op_abi(op, cann_version="9.0")
    assert str(mismatch.value) == f"{op} is not declared for CANN 9.0; declared: 8.0, 8.1"
    with pytest.raises(ProfilerUsageError, match=r"not declared for CANN 9\.3\.1; declared:"):
        registry.resolve_repro_recipe("builder.fused_recurrent_kda", cann_version="9.3.1")


def test_w12_cann_normalization_on_declared_tags(tmp_path):
    raw = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    raw["builders"]["fused_recurrent_kda"]["cann_versions"] = ["9.3.0"]
    path = tmp_path / "patch_tag.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert registry.load_catalog(path) == raw
    assert registry.resolve_repro_recipe("builder.fused_recurrent_kda", cann_version="9.3", path=path)

    raw["cann_versions"].append("9.3.1")
    raw["builders"]["fused_recurrent_kda"]["cann_versions"] = ["9.3.1"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert registry.resolve_repro_recipe("builder.fused_recurrent_kda", cann_version="9.3.1", path=path)
    with pytest.raises(ProfilerUsageError, match=r"not declared for CANN 9\.3; declared: 9\.3\.1"):
        registry.resolve_repro_recipe("builder.fused_recurrent_kda", cann_version="9.3", path=path)


@pytest.mark.parametrize(("builder", "op"), [("hc_pre", "HcPre"), ("hc_post", "HcPost")])
def test_w12_hc_version_extension_preserves_raw_catalog(builder, op):
    raw = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    loaded = registry.load_catalog()
    assert raw["operators"][op]["cann_versions"][-1] == "9.2"
    assert loaded["operators"][op]["cann_versions"] == [*raw["operators"][op]["cann_versions"], "9.3"]
    alias = f"aclnn{op}"
    entry = registry.catalog_entry(alias)
    assert entry == loaded["operators"][op]
    assert entry == registry.lookup_by_abi_id(entry["abi_id"])["entry"]
    assert registry.inspect_op_abi(alias, cann_version="9.3.0")["identity"]["version_supported"]
    assert registry.resolve_repro_recipe(f"builder.{builder}", cann_version="9.3.0")["catalog_operator"] == op


@pytest.mark.parametrize(
    ("alias", "builder"),
    [
        ("aclnnRecurrentKda", "fused_recurrent_kda"),
        ("aclnnChunkKdaFwd", "chunk_kda_fwd"),
        ("FusedKdaGating", "fused_gdn_gating"),
        ("KdaGating", "fused_gdn_gating"),
        ("DSpark", "block_sparse_attention_c8"),
    ],
)
def test_w12_native_builder_aliases_support_cli_cards_and_paging(alias, builder, capsys):
    base = ["inspect-op-abi", "--op", alias, "--version", "9.3.0"]
    assert profiler_main(base) == 0
    card = json.loads(capsys.readouterr().out)
    assert card["card"]["abi_id"] == f"builder.{builder}"
    assert profiler_main([*base, "--page", "0"]) == 0
    page = json.loads(capsys.readouterr().out)
    start, end = page["artifact"]["span"]
    by_span = ["inspect-op-abi", "--span", f"{start}:{end}", "--page", "0", "--version"]
    assert profiler_main([*by_span, "9.3.0"]) == 0
    assert json.loads(capsys.readouterr().out) == page
    assert profiler_main([*by_span, "9.3.1"]) == 2
    assert "not declared for CANN 9.3.1" in capsys.readouterr().err


def test_inspect_op_abi_list_filters_entries_by_cann_version(capsys):
    assert profiler_main(["inspect-op-abi", "--list", "--page", "1", "--page-size", "500"]) == 0
    all_ops = [item["op"] for item in json.loads(capsys.readouterr().out)["items"]]

    assert profiler_main(["inspect-op-abi", "--version", "9.3.0", "--list", "--page", "1", "--page-size", "500"]) == 0
    payload = json.loads(capsys.readouterr().out)
    listed_93 = {item["op"] for item in payload["items"]}
    assert payload["total"] == len(listed_93) < len(all_ops)
    assert {"HcPre", "HcPost", "hc_pre", "hc_post"} <= listed_93
    assert "CausalConv1d" not in listed_93
    assert "aclnnFlashAttentionVarLenScore" not in listed_93
    expected_93 = {
        op for op in all_ops
        if profiler_main(["inspect-op-abi", op, "--version", "9.3.0"]) == 0
    }
    capsys.readouterr()
    assert listed_93 == expected_93
