# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the closure commands using telemetry from the assigned live NPU."""

import json
import os
from hashlib import sha256
from time import perf_counter

import pytest
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_ACTIVE_SKUS,
    STAGE_E_OFFICIAL_TRACK_PINS,
    StackReleasePin,
)
from mindie_agent.sim.schema.stack_contracts import load_five_tuple_ledger
from scripts.ci.sim.weekly_track_audit import main as audit
from scripts.dev.detect_upstream_delta import main as detect
from scripts.dev.ingest_truth_pool import main as ingest
from scripts.dev.solve_minimal_dummy_delta import main as solve

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(29),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU"),
]


def test_closure_commands_on_live_sku(tmp_path, capsys):
    import torch
    import torch_npu

    count = torch_npu.npu.device_count()
    assert count >= 1
    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    results = []
    for size in (16, 32):
        tensor = torch.ones((size, size), device="npu:0", dtype=torch.float16)
        torch_npu.npu.synchronize()
        start = perf_counter()
        product = tensor @ tensor
        torch_npu.npu.synchronize()
        elapsed_us = (perf_counter() - start) * 1_000_000
        observed = product.float().sum().item()
        expected = size ** 3
        results.append({"size": size, "observed": observed, "expected": expected, "elapsed_us": elapsed_us,
                        "ape": abs(observed - expected) / expected * 100})
    assert all(row["elapsed_us"] > 0 and row["ape"] == 0 for row in results)
    pin = StackReleasePin.ASCEND_V0340RC1
    cann = STAGE_E_OFFICIAL_TRACK_PINS[pin]
    manifest = tmp_path / "pin.json"
    manifest.write_text(json.dumps({
        "stack_pin": pin.value, "revision": pin.value.split("@")[1],
        "cann_version": cann, "hardware_sku": sku, "quant_class": "fp16",
    }), encoding="utf-8")
    assert detect(["--manifest", str(manifest), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["metadata"]["hardware_sku"] == sku
    assert solve(["--model", "qwen3-8b", "--hardware", sku, "--quant", "bf16", "--json"]) == 0
    target = json.loads(capsys.readouterr().out)["target"]
    assert target["hw_sku"] == sku

    # A temporary smoke receipt records only the measured matmul workload.
    telemetry = {"visible_devices": count, "sku": sku, "matmuls": results}
    signature = sha256(json.dumps(telemetry, sort_keys=True).encode()).hexdigest()
    measurement = {
        **target, "family": "stage-e-live-matmul", "effective_quant_class": "fp16",
        "model_checkpoint_fingerprint": sha256(b"live matmul of two constant fp16 matrices").hexdigest(),
        "status": "CERTIFIED", "pool_entry_id": "stage-e-live-matmul", "receipt_signature_sha256": signature,
        "clean_sample_count": 1, "clean_max_ape_pct": results[0]["ape"],
        "ood_sample_count": 1, "ood_max_ape_pct": results[1]["ape"],
        "clock_basis": "synchronized_host_monotonic", "metric": "matmul_output_sum",
    }
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"telemetry": telemetry, "entries": [measurement]}), encoding="utf-8")
    output = tmp_path / "ledger.json"
    assert ingest(["--receipt", str(receipt), "--out", str(output)]) == 0
    assert audit(["--ledger", str(output), "--json"]) == 0
    audit_report = json.loads(capsys.readouterr().out)
    assert audit_report["certified"] == 1
    assert load_five_tuple_ledger(output).entries[-1].receipt_signature_sha256 == signature
    receipt.write_text(json.dumps({**measurement, "clean_max_ape_pct": 6.01}), encoding="utf-8")
    assert ingest(["--receipt", str(receipt), "--out", str(output)]) == 2
    assert load_five_tuple_ledger(output).ledger_sha256 == audit_report["payload_sha256"]
