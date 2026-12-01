# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise trace-selected repro generation with the canonical ABI derivation."""

from __future__ import annotations

import csv
import json
import sys
from contextlib import closing
from io import StringIO
from pathlib import Path
import pytest
from mindie_agent.contracts.abi_derivation import derive_captured_abi_invocation
from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler.abi.abi_enrichment import capture_context_from_mapping
from mindie_agent.profiler.abi.op_api_registry import bind_captured_occurrence
from mindie_agent.profiler.cli.main import run_cli
from mindie_agent.profiler.repro import repro_op

_FIA = "aclnnFusedInferAttentionScoreV2"


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.tier0
def test_from_trace_flags_are_exposed_and_exclusive():
    stdout = StringIO()
    assert run_cli(["repro-op", "--schema"], stdout=stdout, stderr=StringIO()) == 0
    options = {entry["name"] for entry in json.loads(stdout.getvalue())["options"]}
    assert {"--from-trace", "--model-config", "--attr"} <= options
    with pytest.raises(SystemExit, match="2"):
        repro_op._parser().parse_args(["--row", "row.json", "--from-trace", "analysis.db"])


@pytest.mark.tier1
def test_csv_context_derivation_blocks_then_unblocks_with_explicit_sparse_mode(
    tmp_path, capsys,
):
    source_dir = tmp_path / "rank_0" / "mindstudio_profiler_output"
    source_dir.mkdir(parents=True)
    source = source_dir / "op_summary_0.csv"
    row = {
        "Op Name": "FIA kernel", "OP Type": _FIA, "Op UID": "fia-2",
        "Input Shapes": '"2,3,8,16;2,4,4,16;2,4,4,16"',
        "Input Data Types": "DT_BF16;DT_BF16;DT_BF16", "Input Formats": "ND;ND;ND",
        "Output Shapes": '"2,3,8,16"', "Output Data Types": "DT_BF16", "Output Formats": "ND",
        "input_tensor_list_lengths": json.dumps({"key": 1, "value": 1}),
        "attrs": "",
    }
    _write_csv(source, [{**row, "Op UID": "fia-1"}, row])
    (tmp_path / "model_config.json").write_text(
        json.dumps({"num_attention_heads": 8, "num_key_value_heads": 4, "softmax_scale": 0.25}),
        encoding="utf-8",
    )
    (source_dir / "profiler_metadata.json").write_text('{"cann_version": "9.0"}', encoding="utf-8")
    output = tmp_path / "repro.py"
    argv = [
        "--from-trace", str(tmp_path), "--op-name", "FIA kernel",
        "--op-uid", "fia-2", "--occurrence-index", "1", "--output", str(output),
        "--flush-mb", "0",
    ]
    assert repro_op.main(argv) == 4
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["status"] == "blocked" and not output.exists()
    assert blocked["occurrence_index"] == 1 and blocked["source"] == str(source)
    assert blocked["missing_required_attrs"] == ["sparse_mode"]
    assert "sparse_mode" in blocked["reason"]
    assert "--attr sparse_mode=value" in blocked["remediation"]
    invocation = blocked["abi_invocation"]
    assert invocation["status"] == "partial_missing_attrs"
    assert "head_dim=16[shapes]" in invocation["call_signature"]
    assert "input_layout=BSND[context]" in invocation["call_signature"]
    assert "scale_value=0.25[context]" in invocation["call_signature"]

    assert repro_op.main([*argv, "--attr", "sparse_mode=0"]) == 0
    ready = json.loads(capsys.readouterr().out)
    manifest = json.loads(Path(ready["manifest_path"]).read_text(encoding="utf-8"))
    assert output.is_file()
    assert ready["status"] == "ready"
    assert ready["occurrence_index"] == 1 and ready["source"] == str(source)
    assert ready["abi_invocation"] == manifest["abi_invocation"]
    assert ready["abi_invocation"]["missing_required_attrs"] == []
    assert "sparse_mode=0[observed]" in ready["abi_invocation"]["call_signature"]

    assert repro_op.main([*argv, "--attr", "sparse_mode=0", "--version", "7.0"]) == 4
    unqualified = json.loads(capsys.readouterr().out)
    assert unqualified["status"] == "blocked"
    assert "unknown_abi" in unqualified["reason"]
    assert unqualified["missing_required_attrs"] == []

    _write_csv(source, [{**row, "Op UID": "fia-1"}, {**row, "input_tensor_list_lengths": ""}])
    assert repro_op.main([*argv, "--attr", "sparse_mode=0"]) == 4
    invalid_slots = json.loads(capsys.readouterr().out)
    assert "tensor_list_layout_unverified" in invalid_slots["reason"]

    invalid_padding_row = {**row, "attrs": json.dumps({"actual_seq_lengths": [4, 4]})}
    _write_csv(source, [{**row, "Op UID": "fia-1"}, invalid_padding_row])
    assert repro_op.main([*argv, "--attr", "sparse_mode=0"]) == 4
    invalid_padding = json.loads(capsys.readouterr().out)
    assert "padding_invalid" in invalid_padding["reason"]


@pytest.mark.tier1
def test_analysis_db_resolves_string_ids_and_explicit_model_config(
    tmp_path, capsys,
):
    source = tmp_path / "analysis.db"
    (tmp_path / "model_config.json").write_text('{"rms_norm_eps": 0.55}', encoding="utf-8")
    config = tmp_path / "explicit.json"
    config.write_text('{"rms_norm_eps": 1e-6}', encoding="utf-8")
    with closing(open_database(source)) as con:
        con.execute("CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT)")
        con.execute(
            "CREATE TABLE COMPUTE_TASK_INFO (name, opType, taskType, inputShapes, inputDataTypes, "
            "inputFormats, outputShapes, outputDataTypes, outputFormats)"
        )
        descriptors = (
            "norm kernel", "aclnnRmsNorm", "AI_VECTOR_CORE", '"4,16;16"',
            "DT_BF16;DT_BF16", "ND;ND", "4,16;4,1", "DT_BF16;FLOAT", "ND;ND",
        )
        con.executemany("INSERT INTO STRING_IDS VALUES (?, ?)", enumerate(descriptors, start=1))
        con.execute("INSERT INTO COMPUTE_TASK_INFO VALUES (1, 2, 3, 4, 5, 6, 7, 8, 9)")
    before = source.read_bytes()
    argv = [
        "--from-trace", str(source), "--op-name", "norm kernel", "--version", "9.0",
        "--model-config", str(config), "--dry-run", "--flush-mb", "0",
    ]
    assert repro_op.main(argv) == 0
    invocation = json.loads(capsys.readouterr().out)["abi_invocation"]
    assert "hidden_dim=16[shapes]" in invocation["call_signature"]
    assert "epsilon=1e-06[context]" in invocation["call_signature"]
    assert repro_op.main([*argv, "--attr", "epsilon=+2.5e-5"]) == 0
    invocation = json.loads(capsys.readouterr().out)["abi_invocation"]
    assert "epsilon=2.5e-05[observed]" in invocation["call_signature"]
    assert source.read_bytes() == before


@pytest.mark.tier1
def test_square_matmul_stays_unobserved_until_explicit_boolean(tmp_path, capsys):
    source = tmp_path / "kernel_details.csv"
    _write_csv(source, [{
        "Type": "aclnnMatmul", "Input Shapes": "2,16;16,16",
        "Input Data Types": "BF16;BF16", "Input Formats": "ND;ND",
        "Output Shapes": "2,16", "Output Data Types": "BF16", "Output Formats": "ND",
    }])
    argv = ["--from-trace", str(source), "--version", "9.0"]
    assert repro_op.main(argv) == 4
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["missing_required_attrs"] == ["cube_math_type", "transpose_b"]
    assert blocked["abi_invocation"]["missing_required_attrs"] == ["transpose_b"]
    assert "required_attrs_absent" in blocked["reason"]
    assert "transpose_b=?[unobserved]" in blocked["abi_invocation"]["call_signature"]
    assert repro_op.main([*argv, "--attr", "transpose_b=false", "--attr", "cube_math_type=0"]) == 4
    provided = json.loads(capsys.readouterr().out)
    assert provided["missing_required_attrs"] == []
    assert "transpose_b=False[observed]" in provided["abi_invocation"]["call_signature"]
    assert "abi_signature_unpinned" in provided["reason"]


@pytest.mark.tier0
def test_binding_preserves_prederived_evidence_without_satisfying_required_attrs():
    invocation = derive_captured_abi_invocation(op_type="aclnnMatmul", source_origin="captured_csv")
    provenance = {"transpose_b": "unobserved"}
    row = {"op_type": "aclnnMatmul", "abi_invocation": invocation, "abi_attr_provenance": provenance}
    unknown = bind_captured_occurrence(row)
    assert unknown["status"] == "unknown_abi"
    assert unknown["abi_invocation"] == invocation.to_compact_dict()
    assert unknown["abi_attr_provenance"] == provenance
    bound = bind_captured_occurrence(row, cann_version="9.0")
    assert bound["status"] != "bound"
    assert {"code": "required_attrs_absent", "names": ["cube_math_type"]} in bound["issues"]
    assert bound["abi_invocation"] == invocation.to_compact_dict()
    assert bound["abi_attr_provenance"] == provenance


@pytest.mark.tier0
def test_capture_context_falls_back_from_metadata_to_model_config_with_precedence() -> None:
    ctx_from_cfg = capture_context_from_mapping(
        model_config={"block_size": 128, "softmax_scale": 0.125},
        metadata={},
    )
    assert ctx_from_cfg.block_size == 128
    assert ctx_from_cfg.softmax_scale == pytest.approx(0.125)

    ctx_meta_wins = capture_context_from_mapping(
        model_config={"block_size": 128, "softmax_scale": 0.125},
        metadata={"block_size": 64, "softmax_scale": 0.25},
    )
    assert ctx_meta_wins.block_size == 64
    assert ctx_meta_wins.softmax_scale == pytest.approx(0.25)
