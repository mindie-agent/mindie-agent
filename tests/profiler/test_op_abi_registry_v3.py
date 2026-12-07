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

import pytest
from mindie_agent.profiler.__main__ import main as profiler_main
from mindie_agent.profiler.abi import op_api_paging
from mindie_agent.profiler.abi import op_api_registry as registry
from mindie_agent.profiler.abi.token_budget import estimate_tokens
from mindie_agent.profiler.bench import abi as bench_abi
from mindie_agent.profiler.bench import operators as bench_operators
from mindie_agent.profiler.sources.events import ProfilerUsageError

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

    # CLI --list --page 1 defaults to 1 item/page (<= 250 tokens honest budget) & deterministic repeatability
    assert profiler_main(["inspect-op-abi", "--list", "--page", "1"]) == 0
    raw_p1 = capsys.readouterr().out
    page1 = json.loads(raw_p1)
    assert page1["schema"] == "mindie-op-abi-registry/3"
    assert page1["page"] == 1
    assert page1["page_size"] == 1
    assert page1["pages"] == 181
    assert page1["total"] == 181
    assert len(page1["items"]) == 1
    assert page1["next_page"] == 2
    assert page1["receipt"]["within_budget"] is True

    assert profiler_main(["inspect-op-abi", "--list", "--page", "1"]) == 0
    assert capsys.readouterr().out == raw_p1

    # Explicit --page-size 50 slices cleanly, reports honest over-budget, and rejects non-positive sizes
    assert profiler_main(["inspect-op-abi", "--list", "--page", "1", "--page-size", "50"]) == 0
    page_50 = json.loads(capsys.readouterr().out)
    assert page_50["page_size"] == 50
    assert page_50["pages"] == 4
    assert len(page_50["items"]) == 50
    assert page_50["receipt"]["within_budget"] is False
    assert profiler_main(["inspect-op-abi", "--list", "--page", "1", "--page-size", "0"]) == 2
    capsys.readouterr()

    # CLI --family filtering respects default page_size across pages
    assert profiler_main(["inspect-op-abi", "--list", "--family", "attention", "--page", "1"]) == 0
    raw_fam = capsys.readouterr().out
    fam_page = json.loads(raw_fam)
    assert fam_page["family"] == "attention"
    assert fam_page["total"] == 41  # 20 C-ABI attention ops + 21 attention builders
    assert fam_page["pages"] == 41
    assert len(fam_page["items"]) == 1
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
