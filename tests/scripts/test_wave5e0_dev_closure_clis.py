# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify Stage-E developer commands against real local JSON and sealed ledgers."""

import ast
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest
from mindie_agent.contracts.diagnostic import DiagnosticGapItem, OnboardingGapLedger
from mindie_agent.contracts.stage_e_admission import (
    ARCHIVED_A2_SKUS,
    STAGE_E_ACTIVE_SKUS,
    STAGE_E_CANONICAL_QUANT_CLASSES,
    STAGE_E_OFFICIAL_TRACK_PINS,
    StackReleasePin,
)
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.sim.model_catalog import CATALOG, CONFIG_DIR
from mindie_agent.sim.schema.stack_contracts import load_five_tuple_ledger
from scripts.ci.sim import weekly_track_audit
from scripts.dev import (
    detect_upstream_delta,
    ingest_truth_pool,
    solve_minimal_dummy_delta,
    sync_lightweight_configs,
)

_PIN = StackReleasePin.ASCEND_V0340RC1
_ROOT = Path(__file__).resolve().parents[2]


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_detect_manifest_checks_live_canonical_inventory(tmp_path, capsys):
    manifest = tmp_path / "pin.json"
    output = tmp_path / "delta.json"
    row = {
        "stack_pin": _PIN.value, "revision": _PIN.value.split("@")[1],
        "cann_version": STAGE_E_OFFICIAL_TRACK_PINS[_PIN],
        "hardware_sku": min(STAGE_E_ACTIVE_SKUS), "quant_class": min(STAGE_E_CANONICAL_QUANT_CLASSES),
    }
    args = ["--manifest", _write(manifest, row), "--out", str(output), "--json"]
    assert detect_upstream_delta.main(args) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(output.read_text(encoding="utf-8"))
    _write(manifest, {**row, "hardware_sku": min(ARCHIVED_A2_SKUS), "quant_class": "w4a16"})
    assert detect_upstream_delta.main(args) == 2
    assert {item["field"] for item in json.loads(capsys.readouterr().out)["deltas"]} == {"hardware_sku", "quant_class"}


def test_detect_reads_real_checkout_head(tmp_path, capsys):
    for args in (("init",), ("-c", "user.name=Stage E", "-c", "user.email=stage-e@example.com",
                             "commit", "--allow-empty", "-m", "Stage E fixture")):
        result = run_owned(ProcessSpec(("git", *args), Deadline.from_timeout(5), cwd=tmp_path))
        assert result.exit_code == 0
    status = detect_upstream_delta.main([
        "--manifest", str(tmp_path), "--pin", _PIN.value, "--cann", STAGE_E_OFFICIAL_TRACK_PINS[_PIN],
        "--hardware", min(STAGE_E_ACTIVE_SKUS), "--quant", "bf16", "--json",
    ])
    assert status == 2
    report = json.loads(capsys.readouterr().out)
    assert [row["field"] for row in report["deltas"]] == ["revision"]
    git = run_owned(ProcessSpec(("git", "rev-parse", "HEAD"), Deadline.from_timeout(5), cwd=tmp_path))
    assert git.exit_code == 0
    assert report["metadata"]["revision"] == git.stdout.decode().strip()


def test_solve_uses_packaged_identity_and_unsealed_gap_report(tmp_path, capsys):
    row = next(row for row in load_five_tuple_ledger().entries if row.family == "glm-5.3-flash")
    args = ["--model", row.family, "--hardware", row.hw_sku, "--quant", row.effective_quant_class, "--json"]
    assert solve_minimal_dummy_delta.main(args) == 0
    probe = json.loads(capsys.readouterr().out)
    assert probe["status"] == "LOCKED" and probe["reason"] == row.lock_reason
    assert probe["target"]["model_checkpoint_fingerprint"] == row.model_checkpoint_fingerprint
    assert probe["probe_layers"] == 1 < probe["native_layers"]
    diagnostic = OnboardingGapLedger(row.family, row.hw_sku, _PIN.value, (
        DiagnosticGapItem("evidence", row.family, "missing OOD samples"),
    ), "collect OOD trace")
    path = _write(tmp_path / "gap.json", asdict(diagnostic))
    assert solve_minimal_dummy_delta.main(["--gap-report", path, "--quant", row.effective_quant_class, "--json"]) == 0
    proposed = json.loads(capsys.readouterr().out)
    assert proposed["blocking_gaps"] == ["missing OOD samples"]
    assert proposed["diagnostic"]["provenance_tier"] == "DIAGNOSTIC_UNSEALED"
    assert proposed["production_prediction"] is False
    assert solve_minimal_dummy_delta.main([*args, "--quant", "w4a16"]) == 2


def test_sync_validates_snapshot_before_publication(tmp_path, capsys):
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    config = json.loads((CONFIG_DIR / CATALOG["qwen3-32b"]).read_text(encoding="utf-8"))
    _write(source / "config.json", config)
    _write(source / "quantize_config.json", {"quant_method": "fp8", "activation_scheme": "dynamic"})
    args = ["--source", str(source), "--dest", str(dest), "--json"]
    assert sync_lightweight_configs.main([*args, "--dry-run"]) == 0
    assert not dest.exists()
    assert json.loads(capsys.readouterr().out)["effective_quant_class"].startswith("fp8")
    assert sync_lightweight_configs.main(args) == 0
    published = {path.name: path.read_bytes() for path in dest.iterdir()}
    assert published == {path.name: path.read_bytes() for path in source.iterdir()}
    _write(source / "quantize_config.json", {"quant_method": "unknown-recipe"})
    assert sync_lightweight_configs.main(args) == 2
    (source / "quantize_config.json").write_text("{", encoding="utf-8")
    assert sync_lightweight_configs.main(args) == 2
    _write(source / "config.json", {**config, "architectures": ["MysteryModel"], "model_type": "mystery_arch_999"})
    assert sync_lightweight_configs.main(args) == 2
    assert published == {path.name: path.read_bytes() for path in dest.iterdir()}


def _evidence():
    row = load_five_tuple_ledger().entries[0]
    return {
        **asdict(row), "status": "CERTIFIED", "lock_reason": "", "pool_entry_id": "unit-evidence",
        "receipt_signature_sha256": sha256(b"scoped clean and ood").hexdigest(),
        "scope": {"phase": "decode", "parallel_topology": "tp=1", "capture_mode": "eager",
                  "feature_flags": [], "verified_layers": 1, "batch_range": [1, 4],
                  "context_len_range": [128, 256], "decode_len_range": [1, 1]},
        "clean_sample_count": 2, "clean_max_ape_pct": 6.0, "ood_sample_count": 2, "ood_max_ape_pct": 12.0,
        "clock_basis": "device_event", "metric": "step_span_us",
    }


def test_truth_pool_seal_and_audit(tmp_path, capsys):
    ledger = tmp_path / "sealed.json"
    args = ["--receipt", _write(tmp_path / "receipt.json", _evidence()), "--out", str(ledger), "--json"]
    assert ingest_truth_pool.main(args) == 0
    proposed = json.loads(capsys.readouterr().out)
    audit = ["--ledger", str(ledger), "--json"]
    assert weekly_track_audit.main(audit) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["certified"] == 1 and report["findings"] == []
    assert report["payload_sha256"] == proposed["payload_sha256"] == load_five_tuple_ledger(ledger).ledger_sha256
    retry = tmp_path / "retry.json"
    assert ingest_truth_pool.main([*args, "--ledger", str(ledger), "--out", str(retry)]) == 0
    assert retry.read_bytes() == ledger.read_bytes()
    proposed["entries"][0]["reason"] = "tampered"
    _write(ledger, proposed)
    assert weekly_track_audit.main(audit) == 2
    capsys.readouterr()

    unpinned = {**_evidence(), "stack_pin_and_cann": f"{_PIN.value}+9.0"}
    assert ingest_truth_pool.main(["--receipt", _write(tmp_path / "other.json", unpinned), "--json"]) == 2


@pytest.mark.parametrize(("field", "bad"), [
    ("hw_sku", min(ARCHIVED_A2_SKUS)), ("hw_sku", "unsupported-sku"),
    ("effective_quant_class", "w4a16"), ("effective_quant_class", "w8a8_proxy"),
    ("receipt_signature_sha256", "".join(["0"] * 64)),
    ("clean_max_ape_pct", 6.01), ("ood_max_ape_pct", 12.01), ("scope", {}),
])
def test_truth_pool_refuses_unsupported_evidence(tmp_path, field, bad):
    receipt = _write(tmp_path / "receipt.json", {**_evidence(), field: bad})
    ledger = tmp_path / "rejected.json"
    assert ingest_truth_pool.main(["--receipt", receipt, "--out", str(ledger)]) == 2
    assert not ledger.exists()


def test_every_closure_tool_directly_imports_stage_e_inventory():
    for module in (detect_upstream_delta, ingest_truth_pool, solve_minimal_dummy_delta,
                   sync_lightweight_configs, weekly_track_audit):
        assert module.__file__ is not None
        tree = ast.parse(Path(module.__file__).read_bytes())
        imported = [
            alias for node in tree.body if isinstance(node, ast.ImportFrom)
            and node.module == "mindie_agent.contracts.stage_e_admission"
            for alias in node.names if alias.name.isupper() or alias.name == "is_supported_effective_quant_class"
        ]
        assert imported, module.__name__
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
        assert {alias.asname or alias.name for alias in imported} <= names
