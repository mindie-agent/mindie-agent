# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""ABI, padding, diff-trace and R1..R6 adversarial coverage.

[Role]
  Exercise the supported end-to-end paths (exact versioned lookup, complete FA
  and GMM slot binding, metadata-exact reproducer generation, diff-trace
  host/comm scenarios, fabric planning/fitting, CLI wiring) plus the R1..R6
  review counterexamples for interval replay, exact lookup, headers, slot
  conservation, descriptor states and layout-qualified padding.

[Invariants]
  * C signatures are grounded by the header parser in the adversarial suite;
    this file covers the public behavior and generated artifacts.
  * No NPU access; ABI builder subprocesses use fake NPU and builder modules.
  * Temporary files stay under ``tmp_path``.

[Timeouts & Locks]
  Pure in-memory work plus bounded generated dry-runs.

[Side-Effect Policy]
  No writes outside ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from mindie_agent.profiler.__main__ import main as profiler_main
from mindie_agent.profiler.abi.op_abi_binding import slot_descriptors
from mindie_agent.profiler.abi.op_abi_descriptors import parse_shape
from mindie_agent.profiler.abi.op_abi_padding import (
    synthesize_group_list,
    synthesize_offsets,
    validate_group_list,
)
from mindie_agent.profiler.abi.op_api_registry import (
    bind_captured_occurrence,
    catalog_entry,
    catalog_operator,
    catalog_summary,
    inspect_op_abi,
    operator_names,
)
from mindie_agent.profiler.bench.fabric_probe import (
    build_fabric_probe_plan,
    emit_fabric_probe_script,
    validate_plan,
)
from mindie_agent.profiler.bench.fabric_probe_fit import fit_calibrated_fabric_profile
from mindie_agent.profiler.repro import repro_op, repro_storage
from mindie_agent.profiler.repro.repro_op import _compact_occurrence, generate_single_op_reproducer
from mindie_agent.profiler.sources import atomic_io as checked_io
from mindie_agent.profiler.sources.events import ProfilerUsageError
from native_abi_fixtures import (
    _parse_header_signature,
    fa_binding,
    fa_row,
    gmm_binding,
    paged_binding,
)


def _pinned_source_path(source):
    """Resolve one ``repository://`` catalog source under an enrolled checkout.

    ``MINDIE_ABI_SOURCE_ROOTS`` is the caller-supplied JSON mapping from the
    catalog ``repo`` id to a local checkout root.  A repo that is not enrolled
    skips cleanly; a missing file beneath an enrolled root is a hard failure.
    """
    import os
    roots = json.loads(os.environ.get("MINDIE_ABI_SOURCE_ROOTS", "{}"))
    root = roots.get(source["repo"])
    if root is None:
        pytest.skip(f"source checkout not enrolled: {source['repo']}")
    path = Path(root) / source["rel_path"]
    assert path.is_file(), f"pinned source missing: {path}"
    return path

def test_catalog_schema_and_counts():
    summary = catalog_summary()
    assert summary["schema"] == "mindie-op-abi-registry/3"
    assert summary["operator_count"] == 53
    assert summary["builder_count"] == 128
    assert summary["canonical_builder_count"] == 107
    assert summary["total_count"] == 181
    assert summary["pinned_signatures"] >= 20
    assert set(summary["padding_modes"]) == {
        "masked_varlen", "grouped_prefix", "full_padded_tensor"}
    assert len(operator_names()) == 53
    op_abi_ids = {name: catalog_entry(name)["abi_id"] for name in operator_names()}
    assert len(set(op_abi_ids.values())) == 53
    assert len({op_abi_ids["HcPre"], op_abi_ids["HcPost"], op_abi_ids["AttnResFwd"]}) == 3

def test_exact_versioned_lookup_and_alias():
    match = catalog_operator("aclnnGroupedMatmulV4", cann_version="9.0")
    assert match and match["name"] == "aclnnGroupedMatmulV4"
    assert match["version_supported"] and match["signature_supported"]
    assert catalog_operator("npu_grouped_matmul", cann_version="9.0")["match"] == "alias"
    assert catalog_operator("aclnnGroupedMatmulV4",
                            cann_version=None)["version_supported"] is False


def test_fa_v1_binding_is_complete_and_conserved():
    binding = fa_binding()
    assert binding["status"] == "bound"
    assert binding["identity"]["catalog_abi_id"].startswith("sha256:")
    assert binding["identity"]["native_abi_sha256"].startswith("sha256:")
    assert binding["conservation"]["exact"] is True
    assert binding["padding"]["bucket_tokens"] == 48
    assert binding["padding"]["effective_tokens"] == 33
    assert binding["padding"]["charged_tokens"] == 33
    assert binding["padding"]["padded_tokens"] == 15


def test_gmm_tensor_list_binding_and_nz_storage():
    binding = gmm_binding()
    assert binding["status"] == "bound"
    assert binding["inputs"][0]["state"] == "tensor_list"
    assert binding["inputs"][0]["items"][0]["layout"] == "ND"
    assert binding["inputs"][1]["items"][0]["layout"] == "FRACTAL_NZ"
    assert binding["padding"]["bucket_tokens"] == 64
    assert binding["padding"]["effective_tokens"] == 64
    assert binding["padding"]["group_mode"] == "cumsum"


def test_paged_attention_binding_and_metadata():
    binding = paged_binding()
    assert binding["status"] == "bound"
    assert binding["padding"]["qualification"]["pa"] is True
    result = generate_single_op_reproducer(binding)
    metadata = result["metadata"]
    assert metadata["install"]
    context = next(item for item in metadata["install"]
                   if item["tensor"] == "context_lens")
    assert context["shape"] == [16] and len(context["values"]) == 16
    table = next(item for item in metadata["install"]
                 if item["tensor"] == "block_table")
    assert table["shape"] == [16, 16]
    assert result["checks"]["block_table_in_bounds"] is True


def test_reproducer_dry_run_and_manifest(tmp_path):
    result = generate_single_op_reproducer(gmm_binding(), output_dir=tmp_path)
    assert result["status"] == "ready"
    assert result["fidelity"] in {"descriptor_synthetic", "value_captured"}
    process = subprocess.run(
        [sys.executable, str(tmp_path / "repro.py"), "--dry-run"],
        capture_output=True, text=True, timeout=20)
    assert process.returncode == 0, process.stderr
    payload = json.loads(process.stdout)
    assert payload["status"] == "dry_run"
    assert payload["failed_checks"] == []
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["schema"] == "mindie-single-op-repro-manifest/1"
    assert manifest["fidelity"] == result["fidelity"]
    assert manifest["checks"]["metadata_installable"] is True


def test_fabric_plan_and_synthetic_recovery():
    tier_ranks = {"intra_package_die": [0, 1],
                  "intra_node_hccs": list(range(8)),
                  "inter_node_roce": [0, 8]}
    plan = build_fabric_probe_plan(
        world_size=16, ranks_per_node=8, duration_s=60,
        topology={"tiers": [
            {"tier": "intra_package_die", "ranks": tier_ranks["intra_package_die"],
             "protocol": "HCCS"},
            {"tier": "intra_node_hccs", "ranks": tier_ranks["intra_node_hccs"],
             "protocol": "HCCS"},
            {"tier": "inter_node_roce", "ranks": tier_ranks["inter_node_roce"],
             "protocol": "RoCE"}]})
    validate_plan(plan)
    assert plan["status"] == "admitted"
    assert {tier["tier"] for tier in plan["tiers"]} == {
        "intra_package_die", "intra_node_hccs", "inter_node_roce"}
    script = emit_fabric_probe_script(plan)
    assert script["syntax_ok"] is True
    samples = []
    for tier, alpha, beta in (("intra_package_die", 2.0, 0.05),
                              ("intra_node_hccs", 8.0, 0.1),
                              ("inter_node_roce", 30.0, 0.55)):
        ranks = tier_ranks[tier]
        for op in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
            for size in (4096, 65536, 1048576):
                samples.append({"tier": tier, "op": op, "bytes": size,
                                "latency_us": alpha + beta * size / 1000.0,
                                "group_size": len(ranks), "group_ranks": ranks,
                                "rank": ranks[0], "validated": True,
                                "protocol": "RoCE" if tier == "inter_node_roce" else "HCCS"})
    profile = fit_calibrated_fabric_profile(plan, samples)
    assert profile["status"] == "partial"
    assert profile["topology_verified"] is False
    assert profile["usable_for_link_override"] is False
    assert profile["tiers"]["intra_node_hccs"]["operations"]["all_reduce"][
        "alpha_us"] == pytest.approx(8.0, rel=1e-6)
    assert profile["tiers"]["intra_node_hccs"]["operations"]["all_reduce"][
        "beta_ns_per_byte"] == pytest.approx(0.1, rel=1e-6)


def test_cli_inspect_op_and_repro_op(tmp_path):
    output = tmp_path / "card.json"
    assert profiler_main(["inspect-op", "aclnnPagedAttention", "--version", "8.0",
                          "--output", str(output)]) == 0
    card = json.loads(output.read_text())
    assert card["schema"] == "mindie-op-abi-card/2"
    binding_path = tmp_path / "binding.json"
    binding_path.write_text(json.dumps(paged_binding()))
    artifacts = tmp_path / "artifacts"
    assert profiler_main(["repro-op", "--row", str(binding_path),
                          "--output-dir", str(artifacts)]) == 0
    assert checked_io.path_exists(artifacts / "repro.py")
    assert checked_io.path_exists(artifacts / "manifest.json")


def test_r8_mutable_alias_recipe_uses_pristine_reset():
    binding = bind_captured_occurrence({
        "op_type": "aclnnApplyRotaryPosEmbV2", "cann_version": "9.0",
        "input_shapes": ["[4,8,128]"] * 4,
        "input_names": ["query_ref", "key_ref", "cos", "sin"],
        "input_dtypes": ["BF16"] * 4, "input_formats": ["ND"] * 4,
        "attrs": {"layout": 1, "rotary_mode": "half"}})
    assert binding["status"] == "bound"
    occurrence = _compact_occurrence(binding)
    assert occurrence["call_plan"]["mutable_aliases"] == ["query_ref", "key_ref"]
    result = generate_single_op_reproducer(binding)
    assert result["status"] == "ready"
    assert "_snapshot(inputs" in result["script"]
    assert "reset()" in result["script"]


def test_inspect_card_is_identity_complete():
    card = inspect_op_abi("aclnnFusedInferAttentionScoreV3", cann_version="9.0")
    assert card["card"]["signature"] == "aclnn_c_api"
    assert card["card"]["pinned"] is True
    assert card["card"]["complete"] is False  # no pinned V3 torch recipe
    assert card["identity"]["source_sha256"]


# ------------------------------------------------------------------- R2
def test_r2_unknown_suffixes_never_prefix_match():
    assert catalog_operator("aclnnMatmulBogusV999") is None
    assert catalog_operator("aclnnFlashAttentionVarLenScoreV999") is None
    binding = bind_captured_occurrence({
        "op_type": "aclnnMatmulBogusV999", "cann_version": "9.2",
        "input_shapes": ["[2,2]", "[2,2]"]})
    assert binding["status"] == "unknown_abi"
    assert binding["raw_input_slots"] == 2
    assert binding["raw_evidence"]["inputs"]["slot_count"] == 2

def test_r2_missing_and_unverified_versions_are_unknown_abi():
    row = {"op_type": "aclnnMatmul", "input_shapes": ["[2,2]", "[2,2]"],
           "output_shapes": ["[2,2]"]}
    binding = bind_captured_occurrence(row)
    assert binding["status"] == "unknown_abi"
    assert binding["cann_version"] is None
    assert binding["issues"][0]["code"] == "unknown_abi_missing_cann_version"
    wrong = bind_captured_occurrence({**row, "cann_version": "9.9"})
    assert wrong["status"] == "unknown_abi"
    assert wrong["issues"][0]["code"] == "unknown_abi_unverified_cann_version"

def test_r2_sources_are_sha_pinned_and_flattening_is_declared():
    catalog = json.loads((Path(__file__).resolve().parents[2] / "mindie_agent" / "profiler" / "data"
                          / "ascend_op_abi_registry.json").read_text())
    checked = 0
    for entry in catalog["operators"].values():
        adapter = entry["flatten_adapter"]
        assert adapter["rule"] and adapter["basis"]
        for source in entry["sources"]:
            if source.get("kind") in {"local_header", "local_header_markdown",
                                      "python_call_site"}:
                path = _pinned_source_path(source)
                payload = path.read_bytes()
                assert "sha256:" + hashlib.sha256(payload).hexdigest() == source["sha256"]
                checked += 1
    assert checked >= 20
    assert catalog["source_pins"]["ops-transformer"]["head"].startswith("a3925fd49c")
    assert catalog["source_pins"]["vllm-ascend"]["head"].startswith("6e3299ab49")

def test_r2_surface_kinds_are_separated():
    catalog = json.loads((Path(__file__).resolve().parents[2] / "mindie_agent" / "profiler" / "data"
                          / "ascend_op_abi_registry.json").read_text())
    for entry in catalog["operators"].values():
        assert entry["surface"] in {"aclnn_c_api", "torch_npu_op", "vllm_ascend_op",
                                    "hccl_collective"}
        assert "c_abi_slots" in entry and "repro_recipe" in entry
        assert entry["c_abi_slots"]["kind"] in {"aclnn_c_api", "torch_schema"}

# ------------------------------------------------------------------- R3
def test_r3_every_pinned_c_signature_matches_its_header():
    catalog = json.loads((Path(__file__).resolve().parents[2] / "mindie_agent" / "profiler" / "data"
                          / "ascend_op_abi_registry.json").read_text())
    checked = 0
    for name, entry in catalog["operators"].items():
        source = entry["sources"][0]
        if source.get("kind") not in {"local_header", "local_header_markdown"}:
            continue
        header_path = _pinned_source_path(source)
        expected = _parse_header_signature(header_path, source["symbol"])
        actual = [param["c_name"] for param in entry["c_abi_slots"]["parameters"]]
        assert actual == expected, name
        checked += 1
    assert checked == 15

def test_r3_audited_arity_and_order():
    fa = catalog_entry("aclnnFlashAttentionVarLenScore")["c_abi_slots"]
    assert len(fa["input_slots"]) == 7
    assert [item["name"] for item in fa["slot_specs"]["outputs"]] == [
        "softmax_max_out", "softmax_sum_out", "softmax_out_out", "attention_out_out"]
    fia3 = catalog_entry("aclnnFusedInferAttentionScoreV3")["c_abi_slots"]
    assert len(fia3["input_slots"]) == 24
    assert fia3["input_slots"][-3:] == ["query_rope", "key_rope",
                                        "key_rope_antiquant_scale"]
    assert fia3["parameters"][1]["cat"] == "tensor_list"
    qli = catalog_entry("QuantLightningIndexer")["c_abi_slots"]
    assert qli["input_slots"][:5] == ["query", "key", "weights",
                                      "query_dequant_scale", "key_dequant_scale"]
    assert len(qli["output_slots"]) == 1
    rope_v2 = catalog_entry("aclnnApplyRotaryPosEmbV2")["c_abi_slots"]
    assert len(rope_v2["input_slots"]) == 4
    assert "actual_seq_lens" not in rope_v2["input_slots"]
    assert "rotary_mode" in rope_v2["attr_slots"]
    gmm = catalog_entry("aclnnGroupedMatmulV4")["c_abi_slots"]
    assert gmm["input_slots"][-1] == "activation_quant_offset"
    assert len(gmm["input_slots"]) == 12 and len(gmm["output_slots"]) == 3
    swiglu = catalog_entry("GroupedMatmulSwigluQuant")["c_abi_slots"]
    assert "x_scale" in swiglu["input_slots"]
    assert len(swiglu["output_slots"]) == 3
    routing = catalog_entry("MoeInitRoutingV2")["c_abi_slots"]
    assert len(routing["input_slots"]) == 2
    assert routing["output_slots"][-1] == "expert_tokens_before_capacity_out"
    finalize = catalog_entry("MoeFinalizeRoutingV2")["c_abi_slots"]
    assert "group_list" not in finalize["input_slots"]
    assert finalize["slot_specs"]["inputs"][6]["optional"] is True
    dispatch = catalog_entry("MoeDistributeDispatchV3")["c_abi_slots"]
    assert len(dispatch["input_slots"]) == 6 and len(dispatch["output_slots"]) == 7
    combine = catalog_entry("MoeDistributeCombineV3")["c_abi_slots"]
    assert len(combine["input_slots"]) == 17
    assert combine["slot_specs"]["inputs"][4]["optional"] is False
    mla = catalog_entry("MlaPrologV2")["c_abi_slots"]
    assert len(mla["input_slots"]) == 19 and len(mla["output_slots"]) == 3
    assert mla["input_slots"][-1] == "smooth_scales_cq"
    assert catalog_entry("aclnnMatmul")["c_abi_slots"]["kind"] == "aclnn_c_api"
    assert catalog_entry("QuantBatchMatmulV3")["c_abi_slots"]["kind"] == "torch_schema"

def test_r3_recipes_are_capability_qualified():
    for name in operator_names():
        entry = catalog_entry(name)
        recipe = entry["repro_recipe"]
        if not recipe["supported"]:
            assert recipe["unsupported_reason"], name
        if recipe["multi_rank_required"]:
            assert entry["surface"] in {"hccl_collective", "aclnn_c_api"}
        if recipe["status"] != "ready":
            continue
        for reference in recipe["keyword"].values():
            for kind, value in reference.items():
                if kind in {"input", "output", "list"}:
                    all_slots = (entry["c_abi_slots"]["input_slots"]
                                 + entry["c_abi_slots"]["output_slots"])
                    assert value in all_slots, (name, value)
    paged = catalog_entry("aclnnPagedAttention")["repro_recipe"]
    assert paged["output_buffers"] == ["out"]
    assert paged["keyword"]["out"] == {"output": "out"}
    for name in operator_names():
        recipe = catalog_entry(name)["repro_recipe"]
        if recipe["status"] == "ready":
            assert recipe["repro_supported"] is True
            assert recipe["signature"]["verified"] is True
        else:
            assert recipe["repro_supported"] is False
            assert recipe["unsupported_reason"]

# ------------------------------------------------------------- R4 / R5
def test_r4_middle_hole_is_preserved_not_collapsed():
    row = fa_row(input_shapes=["[2,2]", "", "[2]"] + ["[2]"] * 4,
                 input_dtypes=["BF16", "", "BF16"] + ["BF16"] * 4,
                 input_formats=["ND", "", "ND"] + ["ND"] * 4)
    parsed = slot_descriptors(row, "input")
    assert len(parsed["slots"]) == 7
    assert parsed["slots"][1]["state"] == "absent"
    assert parsed["slots"][2]["state"] == "tensor"

def test_r4_extra_outputs_are_conserved_and_block_repro():
    binding = bind_captured_occurrence({
        "op_type": "aclnnMatmul", "cann_version": "9.2",
        "input_shapes": ["[2,2]", "[2,2]"],
        "input_dtypes": ["BF16", "BF16"], "input_formats": ["ND", "ND"],
        "output_shapes": ["[2,2]", "[2,2]", "[2,2]"],
        "output_dtypes": ["BF16"] * 3, "output_formats": ["ND"] * 3})
    assert binding["status"] == "incomplete"
    codes = [issue["code"] for issue in binding["issues"]]
    assert "unexpected_output_slots" in codes
    extras = next(issue for issue in binding["issues"]
                  if issue["code"] == "unexpected_output_slots")
    assert len(extras["slots"]) == 2
    assert extras["slots"][0]["shape"] == [2, 2]
    with pytest.raises(ProfilerUsageError):
        generate_single_op_reproducer(binding)

def test_r4_extra_inputs_are_conserved():
    binding = bind_captured_occurrence(fa_row(
        input_shapes=["[48,8,128]"] * 8,
        input_dtypes=["BF16"] * 8, input_formats=["ND"] * 8))
    assert binding["status"] == "incomplete"
    extras = next(issue for issue in binding["issues"]
                  if issue["code"] == "unexpected_input_slots")
    assert extras["count"] == 1 and extras["slots"][0]["shape"] == [48, 8, 128]

def test_r4_missing_shapes_keep_dtype_and_layout_columns():
    binding = bind_captured_occurrence({
        "op_type": "aclnnMatmul", "cann_version": "9.2",
        "input_dtypes": ["BF16", "BF16"], "input_formats": ["ND", "ND"],
        "output_shapes": ["[2,2]"]})
    assert binding["status"] != "bound"
    assert binding["raw_input_slots"] == 2
    assert len(binding["inputs"]) == 2
    assert all(record["state"] == "missing" for record in binding["inputs"])
    assert [record["dtype"] for record in binding["inputs"]] == ["bf16", "bf16"]
    assert [record["layout"] for record in binding["inputs"]] == ["ND", "ND"]

def test_r4_mixed_mapping_sequence_is_invalid_not_a_crash():
    parsed = slot_descriptors({"input_shapes": [
        {"shape": [2, 2], "dtype": "BF16", "layout": "ND"}, "[2,2]"]}, "input")
    assert parsed["issues"][0]["code"] == "descriptor_not_a_mapping"
    assert parsed["slots"][1]["state"] == "invalid"

def test_r5_states_absent_undefined_missing_invalid_scalar_tensor():
    assert parse_shape("") == (None, "missing")
    assert parse_shape("NULL") == (None, "missing")
    assert parse_shape("[]") == ([], "scalar")
    assert parse_shape("[0,2]") == ([0, 2], "tensor")
    assert parse_shape("[-1,2]") == ([-1, 2], "invalid")
    row = fa_row(input_shapes=["[2,2]", "[]", "[0,2]", "[-1,2]", "",
                               "[2,2]", "[2,2]"],
                 input_dtypes=["DT_UNDEFINED", "BF16", "BF16", "BF16", "",
                               "BF16", "BF16"],
                 input_formats=["NULL", "ND", "ND", "ND", "", "ND", "ND"])
    parsed = slot_descriptors(row, "input")
    assert [slot["state"] for slot in parsed["slots"]] == [
        "missing", "scalar", "tensor", "invalid", "absent", "tensor", "tensor"]

def test_r5_invalid_shape_never_becomes_a_scalar():
    binding = bind_captured_occurrence({
        "op_type": "aclnnMatmul", "cann_version": "9.2",
        "input_shapes": ["[-1,2]", "[2,2]"],
        "input_dtypes": ["BF16", "BF16"], "input_formats": ["ND", "ND"],
        "output_shapes": ["[2,2]"], "output_dtypes": ["BF16"],
        "output_formats": ["ND"]})
    first = binding["inputs"][0]
    assert first["state"] == "invalid" and first["shape"] == [-1, 2]
    assert binding["status"] != "bound"

def test_r5_undefined_slot_is_distinct_and_not_allocated():
    row = fa_row(input_shapes=["[]", "[2,2]", "[2,2]", "[2,2]", "[2,2]", "[2,2]",
                              "[2,2]"],
                 input_dtypes=["DT_UNDEFINED", "BF16", "BF16", "BF16", "BF16",
                               "BF16", "BF16"],
                 input_formats=["NULL", "ND", "ND", "ND", "ND", "ND", "ND"])
    binding = bind_captured_occurrence(row)
    first = binding["inputs"][0]
    assert first["state"] == "undefined"
    assert first["present"] is False
    assert first["dtype_raw"] == "DT_UNDEFINED"
    assert first["layout_raw"] == "NULL"
    assert binding["status"] == "incomplete"

def test_r5_unknown_dtype_literal_blocks_binding():
    row = fa_row(input_dtypes=["MYSTERY", "BF16", "BF16", "BF16", "BF16", "BF16",
                               "BF16"])
    binding = bind_captured_occurrence(row)
    assert binding["status"] == "incomplete"
    assert "dtype_unknown" in [issue["code"] for issue in binding["issues"]]
    assert binding["inputs"][0]["dtype_raw"] == "MYSTERY"

def test_r5_required_attr_with_none_is_absent():
    row = fa_row(attrs={**fa_row()["attrs"], "num_heads": None})
    binding = bind_captured_occurrence(row)
    assert "required_attrs_absent" in [issue["code"] for issue in binding["issues"]]
    assert "head_num" in next(issue for issue in binding["issues"]
                              if issue["code"] == "required_attrs_absent")["names"]

# ------------------------------------------------------------------- R6
def test_r6_bsh_uses_the_batch_axis():
    row = fa_row(input_shapes=["[2,64,128]"] * 7,
                 attrs={**fa_row()["attrs"], "input_layout": "BSH",
                        "actual_seq_q_len": [10, 20],
                        "actual_seq_kv_len": [10, 20]})
    binding = bind_captured_occurrence(row)
    assert binding["padding"]["bucket_tokens"] == 2 * 64
    assert binding["padding"]["logical_tokens"] == 30
    assert binding["padding"]["effective_tokens"] == 30

def test_r6_tnd_tail_rule_is_device_qualified():
    row = fa_row(attrs={**fa_row()["attrs"], "device": "arch22"})
    binding = bind_captured_occurrence(row)
    codes = [violation["code"] for violation in binding["padding"]["violations"]]
    assert "sequence_tail_not_equal_bucket" in codes
    generic = bind_captured_occurrence(fa_row())
    assert "sequence_tail_not_equal_bucket" not in [
        violation["code"] for violation in generic["padding"]["violations"]]

def test_r6_pa_and_non_pa_kv_encoding_are_distinct():
    row = {"op_type": "aclnnFusedInferAttentionScoreV2", "cann_version": "9.0",
           "input_shapes": ["[16,8,128]", "[16,128]", "[16,128]"],
           "input_names": ["query", "key", "value"],
           "input_dtypes": ["BF16"] * 3, "input_formats": ["ND"] * 3,
           "output_shapes": ["[16,8,128]"], "output_names": ["attention_out"],
           "output_dtypes": ["BF16"], "output_formats": ["ND"],
           "attrs": {"input_layout": "TND", "num_heads": 8,
                     "num_key_value_heads": 8, "scale_value": 0.088,
                     "block_table": [[0, 1]], "actual_seq_lengths": [16],
                     "actual_seq_lengths_kv": [16, 8]}}
    binding = bind_captured_occurrence(row)
    assert binding["padding"]["qualification"]["pa"] is True
    assert binding["padding"]["qualification"]["kv_mode"] == {
        "PA": "lengths", "non_PA": "cumsum"}

def test_r6_group_list_types_validate_exactly():
    bad = validate_group_list([32, 30, 73], 0, 128)
    assert not bad["valid"]
    assert {item["code"] for item in bad["violations"]} >= {
        "group_list_not_monotone"}
    out_of_bounds = validate_group_list([32, 64, 200], 0, 128)
    assert any(item["code"] == "group_list_out_of_bounds"
               for item in out_of_bounds["violations"])
    counts = validate_group_list([32, 0, 41], 1, 128)
    assert counts["routed_tokens"] == 73 and counts["valid"]
    pairs = validate_group_list([0, 32, 1, 41], 2, 128, num_groups=4)
    assert pairs["routed_tokens"] == 73 and pairs["valid"]
    assert not validate_group_list([0, 32, 1], 2, 128)["valid"]

def test_r6_effective_zero_is_not_replaced_by_the_bucket():
    row = fa_row(attrs={**fa_row()["attrs"], "effective_tokens": 0})
    binding = bind_captured_occurrence(row)
    assert binding["padding"]["effective_tokens"] == 0
    assert binding["padding"]["logical_tokens"] == 0
    assert binding["padding"]["charged_tokens"] == 0

def test_r6_leading_zero_offsets_are_emitted_and_checked():
    assert synthesize_offsets([10, 20], cumulative=True, leading_zero=True) == [0, 10, 30]
    assert synthesize_offsets([10, 20], cumulative=False) == [10, 20]
    row = fa_row(attrs={**fa_row()["attrs"], "actual_seq_q_len": [0, 33],
                        "actual_seq_kv_len": [0, 33]})
    binding = bind_captured_occurrence(row)
    assert binding["padding"]["effective_tokens"] == 33
    assert binding["padding"]["logical_tokens"] == 33

def test_r6_group_count_comes_from_the_allocated_tensor():
    values = synthesize_group_list(48, 3, 0)
    assert len(values) == 3 and values[-1] == 48
    assert synthesize_group_list(48, 3, 1) == [16, 16, 16]
    assert synthesize_group_list(48, 3, 2) == [0, 16, 1, 16, 2, 16]



@pytest.fixture
def fake_abi_builder(tmp_path, monkeypatch):
    modules = tmp_path / "modules"
    bench = modules / "mindie_agent" / "profiler" / "bench"
    bench.mkdir(parents=True)
    for package in (bench, bench.parent, bench.parent.parent):
        (package / "__init__.py").touch()
    (bench / "operators_common.py").write_text(
        """import sys

def bootstrap_vllm_ascend_custom_op_env(*, allow_cpu_smoke=False):
    assert allow_cpu_smoke is False
    assert "torch_npu" not in sys.modules
""",
        encoding="utf-8",
    )
    (bench / "operators.py").write_text(
        """import os
import sys
import time

def build_operator_enqueue(torch, case, context):
    assert context["device"]["ordinal"] == 0
    assert case["builder"] in {"fused_recurrent_kda", "add_rms_norm"}
    def enqueue():
        torch.launches += 1
        mode = os.environ.get("FAKE_BUILDER_MODE")
        if mode == "fail":
            raise SystemExit(17)
        if mode == "hang":
            print("fake builder entered", file=sys.stderr, flush=True)
            time.sleep(30)
    return enqueue
""",
        encoding="utf-8",
    )
    (modules / "torch_npu.py").touch()
    (modules / "torch.py").write_text(
        """import atexit
import json
import os
import sys
from types import SimpleNamespace

launches = flushes = timed = npu_seed = seed = flush_bytes = device = 0
int8 = object()

def set_device(ordinal):
    global device
    device = ordinal

def manual_seed(value):
    global seed
    seed = value

def manual_seed_all(value):
    global npu_seed
    npu_seed = value

class Event:
    def __init__(self, *, enable_timing):
        assert enable_timing
    def record(self):
        self.launches = launches
    def synchronize(self):
        pass
    def elapsed_time(self, end):
        global timed
        assert end.launches == self.launches + 1
        timed += 1
        if os.environ.get("FAKE_BUILDER_MODE") == "unstable" and timed % 2 == 0:
            return 0.03
        return 0.01

class Flush:
    def zero_(self):
        global flushes
        flushes += 1
    def sum(self):
        pass

def zeros(size, *, dtype, device):
    global flush_bytes
    assert dtype is int8 and device == "npu:0"
    flush_bytes = size
    return Flush()

npu = SimpleNamespace(
    is_available=lambda: os.environ.get("FAKE_BUILDER_MODE") != "missing_npu",
    set_device=set_device, manual_seed_all=manual_seed_all, Event=Event,
    synchronize=lambda: None,
)

@atexit.register
def report():
    print(json.dumps({
        "launches": launches, "timed": timed, "flushes": flushes,
        "flush_bytes": flush_bytes, "seed": seed, "npu_seed": npu_seed,
        "device": device, "visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    }), file=sys.stderr)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(modules))
    monkeypatch.setattr(repro_storage, "short_root", lambda: tmp_path / "cas")


def test_abi_builder_run_executes_staged_script(fake_abi_builder, tmp_path, capsys):
    out_dir = tmp_path / "output"
    receipt = {
        "schema_version": "mindie-lease-receipt/1", "lease_id": "repro-test",
        "fence_token": 42, "coordination_epoch": 1, "allowed_phy_ids": [0],
        "ascend_rt_visible_devices": "0", "host_alias": "test-host",
    }
    rc = repro_op.main([
        "--abi-id", "builder.fused_recurrent_kda", "--run", "--allowed-phy-ids", "0",
        "--lease-json", json.dumps(receipt), "--output-dir", str(out_dir),
        "--warmup", "4", "--iters", "12", "--flush-mb", "256", "--run-timeout-s", "45",
        "--max-cv-pct", "2.5", "--l2-bytes", "1048576", "--seed", "37",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["generation_status"] == "ready"
    assert payload["status"] == "ok"
    execution = payload["execution"]
    assert execution["returncode"] == 0
    assert Path(execution["script_path"]) == out_dir / "repro.py"
    assert Path(execution["script_path"]).is_file()
    assert (out_dir / "manifest.json").is_file()
    assert payload["lease"]["lease_id"] == "repro-test"
    assert payload["lease"]["allowed_phy_ids"] == [0]
    assert execution["result"]["status"] == "ok"
    assert execution["result"]["case"]["builder"] == "fused_recurrent_kda"
    assert execution["result"]["gate"]["max_cv_pct"] == 2.5
    assert execution["result"]["cache"]["l2_bytes"] == 1048576
    assert execution["result"]["cache"]["l2_source"] == "explicit_arg"
    assert execution["result"]["cache"]["cold_verified"] is True
    assert json.loads(execution["stderr"]) == {
        "launches": 16, "timed": 12, "flushes": 12, "flush_bytes": 256 * 1024**2,
        "seed": 37, "npu_seed": 37, "device": 0, "visible": "0",
    }


def test_abi_builder_unstable_run_preserves_statistics(fake_abi_builder, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_BUILDER_MODE", "unstable")
    assert repro_op.main([
        "--abi-id", "builder.fused_recurrent_kda", "--run", "--chip", "Ascend950DT_9582",
        "--warmup", "0", "--iters", "10", "--flush-mb", "128",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["generation_status"] == "ready"
    assert payload["status"] == "unstable"
    receipt = payload["execution"]["result"]
    assert receipt["status"] == "unstable"
    assert receipt["unstable_reason"] == "cv_exceeded_threshold"
    assert receipt["cache"]["l2_bytes"] == 134217728
    assert receipt["cache"]["l2_source"] == "hardware_preset"
    assert receipt["cache"]["cold_verified"] is True
    assert receipt["p50_us"] == pytest.approx(20.0)
    assert receipt["p90_us"] == pytest.approx(30.0)
    assert receipt["min_us"] == pytest.approx(10.0)
    assert receipt["max_us"] == pytest.approx(30.0)
    assert receipt["cv_pct"] == pytest.approx(52.70462767)


@pytest.mark.parametrize(("mode", "expected_rc", "message"), [
    ("fail", 17, None),
    ("missing_npu", 1, "requires an available NPU"),
    ("hang", 124, "fake builder entered"),
])
def test_abi_builder_run_propagates_failure(
    fake_abi_builder, monkeypatch, capsys, mode, expected_rc, message,
):
    monkeypatch.setenv("FAKE_BUILDER_MODE", mode)
    monkeypatch.setattr(repro_op, "which_native", lambda *_args, **_kwargs: None)
    timeout = "2" if mode == "hang" else "15"
    rc = repro_op.main([
        "--abi-id", "builder.fused_recurrent_kda", "--run", "--flush-mb", "0",
        "--run-timeout-s", timeout,
    ])
    assert rc == expected_rc
    payload = json.loads(capsys.readouterr().out)
    assert payload["generation_status"] == "ready"
    assert payload["status"] == ("timeout" if mode == "hang" else "failed")
    execution = payload["execution"]
    assert execution["returncode"] == expected_rc
    assert not Path(execution["script_path"]).exists()
    if message is not None:
        assert message in execution["stderr"]
    if mode == "hang":
        assert execution["result"] == {"status": "timeout", "timeout_s": 2.0}


def test_abi_operator_run_uses_linked_builder(fake_abi_builder, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(repro_op, "which_native", lambda *_args, **_kwargs: None)
    abi_id = catalog_entry("aclnnAddRmsNorm")["abi_id"]
    output = tmp_path / "linked.py"
    assert repro_op.main([
        "--abi-id", abi_id, "--run", "--output", str(output),
        "--warmup", "0", "--iters", "5", "--flush-mb", "0",
    ]) == 0
    execution = json.loads(capsys.readouterr().out)["execution"]
    assert execution["result"]["case"]["builder"] == "add_rms_norm"
    assert output.is_file()
    assert json.loads(execution["stderr"])["launches"] == 5


@pytest.mark.parametrize("extra_args", [[], ["--dry-run"]])
def test_abi_builder_metadata_without_run(extra_args, tmp_path, capsys):
    abi_id = "builder.fused_recurrent_kda"
    output_dir = tmp_path / "unused"
    assert repro_op.main(["--abi-id", abi_id, "--output-dir", str(output_dir), *extra_args]) == 0
    assert json.loads(capsys.readouterr().out) == repro_op.resolve_repro_entry_by_abi_id(abi_id)
    assert not output_dir.exists()


def test_abi_run_blocks_without_executable_recipe(capsys):
    abi_id = catalog_entry("GroupedMatmulSwigluQuant")["abi_id"]
    assert repro_op.main(["--abi-id", abi_id, "--run"]) == 4
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "blocked"
    assert "no runnable builder or executable recipe" in payload["reason"]


def test_abi_callable_recipe_requires_bound_occurrence(capsys):
    abi_id = catalog_entry("aclnnPagedAttention")["abi_id"]
    assert repro_op.main(["--abi-id", abi_id, "--run"]) == 4
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "blocked"
    assert "requires a bound occurrence via --row or --capture" in payload["reason"]


def test_abi_builder_script_bootstraps_custom_op_env_before_torch_npu():
    entry = repro_op.resolve_repro_entry_by_abi_id("builder.hc_pre", cann_version="9.3.0")
    generated = repro_op._generate_abi_reproducer(entry, repro_op.argparse.Namespace(
        output=None, output_dir=None, warmup=1, iters=5, flush_mb=0,
        max_cv_pct=5.0, l2_bytes=None, seed=0, version="9.3.0", dry_run=False,
    ))
    script = generated["script"]
    boot_pos = script.index("bootstrap_vllm_ascend_custom_op_env(allow_cpu_smoke=False)")
    npu_pos = script.index("import torch_npu")
    assert boot_pos < npu_pos


@pytest.mark.parametrize("bad_timeout", ["-1", "0", "nan", "inf"])
def test_abi_run_invalid_timeout_blocks_cleanly_before_staging(tmp_path, capsys, bad_timeout):
    out_file = tmp_path / "should_not_exist.py"
    rc = repro_op.main([
        "--abi-id", "builder.fused_recurrent_kda", "--run",
        "--output", str(out_file),
        "--run-timeout-s", bad_timeout,
    ])
    assert rc == 4
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "blocked"
    assert "--run-timeout-s" in payload["reason"]
    assert not out_file.exists()
