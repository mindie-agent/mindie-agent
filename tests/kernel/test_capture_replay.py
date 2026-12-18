# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock analytical and live-NPU tests for capture_replay, MoE routing histograms, and Schulman k3 KL."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import pickle
import random
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.kernel.target_kit.capture_replay import (
    CAPTURE_MANIFEST_SCHEMA,
    CaptureAdapter,
    CapturedCallRecord,
    CaptureManifest,
    TensorMeta,
    _load_artifact_data,
    analyze_routing_histogram,
    capture_module_calls,
    compare_logits_k3,
    evaluate_prefill_vs_decode_k3_kl,
    load_captured_manifest,
    main,
    replay_captured_call,
)


def _write_real_manifest(
    root: Path,
    payload_bytes: bytes = b"real-captured-tensor-payload-bytes",
    *,
    payload_name: str = "call_000.pt",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    payload_path = root / payload_name
    payload_path.write_bytes(payload_bytes)
    digest = hashlib.sha256(payload_bytes).hexdigest()

    meta_in = TensorMeta(
        name="arg_0",
        shape=(64, 128, 256),
        stride=(65536, 256, 1),
        dtype="torch.bfloat16",
        device="npu:0",
        is_contiguous=False,
        numel=64 * 128 * 256,
        nbytes=64 * 128 * 256 * 2,
    )
    meta_kw = TensorMeta(
        name="kv_scale",
        shape=(64, 128),
        stride=(256, 1),
        dtype="torch.float32",
        device="npu:0",
        is_contiguous=False,
        numel=64 * 128,
        nbytes=64 * 128 * 4,
    )
    meta_out = TensorMeta(
        name="out",
        shape=(64, 128, 256),
        stride=(32768, 256, 1),
        dtype="torch.bfloat16",
        device="npu:0",
        is_contiguous=True,
        numel=64 * 128 * 256,
        nbytes=64 * 128 * 256 * 2,
    )
    record = CapturedCallRecord(
        call_index=0,
        module_name="qsa_attn_layer0",
        inputs=(meta_in,),
        kwargs_meta=(meta_kw,),
        outputs=(meta_out,),
        payload_file=payload_name,
        payload_sha256=digest,
    )
    manifest = CaptureManifest(
        schema_version=CAPTURE_MANIFEST_SCHEMA,
        name="qsa_attn_layer0",
        module_class="vllm_ascend.attention.AttentionLayer",
        calls=(record,),
    )
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path


@pytest.mark.tier0
def test_manifest_roundtrip_stride_integrity_and_tamper_detection(tmp_path: Path) -> None:
    capture_dir = tmp_path / "capture_qsa"
    manifest_path = _write_real_manifest(capture_dir)

    loaded_file = load_captured_manifest(manifest_path, verify_sha256=True)
    loaded_dir = load_captured_manifest(capture_dir, verify_sha256=True)
    assert loaded_file.schema_version == CAPTURE_MANIFEST_SCHEMA
    assert loaded_dir.calls == loaded_file.calls
    assert len(loaded_file.calls) == 1

    rec = loaded_file.calls[0]
    assert rec.inputs[0].shape == (64, 128, 256)
    assert rec.inputs[0].stride == (65536, 256, 1)
    assert rec.inputs[0].is_contiguous is False
    assert rec.kwargs_meta[0].name == "kv_scale"
    assert rec.outputs[0].is_contiguous is True

    # Tampering a single payload byte must fail SHA-256 verification.
    payload_path = capture_dir / "call_000.pt"
    payload_path.write_bytes(b"real-captured-tensor-payload-byteZ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_captured_manifest(manifest_path, verify_sha256=True)

    # Metadata-only inspection remains available when verify_sha256=False.
    unchecked = load_captured_manifest(manifest_path, verify_sha256=False)
    assert unchecked.calls[0].inputs[0].stride == (65536, 256, 1)

    # Path traversal in payload_file must be rejected.
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["calls"][0]["payload_file"] = "../escape.pt"
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe payload_file"):
        load_captured_manifest(bad_manifest, verify_sha256=True)

    # Missing payload file must fail with FileNotFoundError.
    payload_path.unlink()
    with pytest.raises(FileNotFoundError, match="captured payload missing"):
        load_captured_manifest(manifest_path, verify_sha256=True)

    # Invalid dataclass arguments rejected.
    with pytest.raises(ValueError, match="rank mismatch"):
        TensorMeta("x", (4, 4), (4,), "torch.float32", "cpu", True, 16, 64)
    with pytest.raises(ValueError, match="either both be None or both be set"):
        CapturedCallRecord(0, "m", (), (), (), "call_000.pt", None)

    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules


@pytest.mark.tier0
def test_routing_histogram_exact_formulas_and_regimes() -> None:
    # 1. Perfectly uniform cyclic routing: T=128, k=8, E=256 -> every expert gets exactly 4 tokens.
    num_tokens, top_k, num_experts = 128, 8, 256
    balanced = [[(t * top_k + j) % num_experts for j in range(top_k)] for t in range(num_tokens)]
    rep_bal = analyze_routing_histogram(balanced, num_experts=num_experts)

    expected_uniform = num_experts * (1.0 - (1.0 - top_k / num_experts) ** num_tokens)
    expected_ceiling = min(num_experts, num_tokens * top_k)
    assert rep_bal.num_tokens == 128
    assert rep_bal.top_k == 8
    assert rep_bal.total_assignments == 1024
    assert rep_bal.active_experts == 256
    assert math.isclose(rep_bal.uniform_expected_active_experts, expected_uniform, rel_tol=1e-12)
    assert math.isclose(rep_bal.uniform_expected_active, expected_uniform, rel_tol=1e-12)
    assert math.isclose(rep_bal.active_ratio_vs_uniform, 256.0 / expected_uniform, rel_tol=1e-12)
    assert rep_bal.scaffold_ceiling_active_experts == expected_ceiling
    assert rep_bal.scaffold_ceiling_active == expected_ceiling
    assert math.isclose(rep_bal.active_ratio_vs_scaffold_ceiling, 256.0 / expected_ceiling, rel_tol=1e-12)
    assert math.isclose(rep_bal.weight_read_scale_vs_scaffold_ceiling, 256.0 / expected_ceiling, rel_tol=1e-12)
    assert rep_bal.max_tokens_per_expert == 4
    assert math.isclose(rep_bal.mean_tokens_per_active_expert, 4.0, rel_tol=1e-12)
    assert math.isclose(rep_bal.gini_skew, 0.0, abs_tol=1e-12)
    assert math.isclose(rep_bal.top10_expert_share, 40.0 / 1024.0, rel_tol=1e-12)
    assert rep_bal.routing_regime == "uniform"
    assert rep_bal.hbm_traffic_warning is None

    # 2. Deterministic random uniform without-replacement sampling per token.
    rng = random.Random(20260401)
    uniform_sample = [rng.sample(range(num_experts), top_k) for _ in range(num_tokens)]
    rep_unif = analyze_routing_histogram(uniform_sample, num_experts=num_experts)
    assert 0.90 <= rep_unif.active_ratio_vs_uniform <= 1.05
    assert rep_unif.routing_regime == "uniform"
    assert rep_unif.hbm_traffic_warning is None

    # 3. Highly concentrated ZCode-v6-like routing: only 64 of 256 experts active, top-8 carry heavy load.
    concentrated: list[list[int]] = []
    for t in range(num_tokens):
        row = [0, 1, 2, 3, (t % 12) + 4, (t % 16) + 16, (t % 16) + 32, (t % 16) + 48]
        concentrated.append(row)
    rep_conc = analyze_routing_histogram(concentrated, num_experts=num_experts)
    assert rep_conc.active_experts == 64
    assert math.isclose(rep_conc.weight_read_scale_vs_uniform, 64.0 / expected_uniform, rel_tol=1e-12)
    assert rep_conc.scaffold_ceiling_active_experts == 256
    assert math.isclose(rep_conc.weight_read_scale_vs_scaffold_ceiling, 64.0 / 256.0, rel_tol=1e-12)
    assert rep_conc.weight_read_scale_vs_uniform < 0.30
    assert rep_conc.gini_skew > 0.75
    assert rep_conc.top10_expert_share > 0.55
    assert rep_conc.hot_experts[0] == (0, 128)
    assert rep_conc.routing_regime == "highly_concentrated"
    assert rep_conc.hbm_traffic_warning is not None
    assert "overestimates" in rep_conc.hbm_traffic_warning

    # 4. Moderately skewed routing: ~190 active experts -> ~1.32x HBM overestimate warning.
    mod_skew: list[list[int]] = []
    for t in range(num_tokens):
        mod_skew.append([((t * top_k + j) % 190) for j in range(top_k)])
    rep_mod = analyze_routing_histogram(mod_skew, num_experts=num_experts)
    assert rep_mod.active_experts == 190
    assert rep_mod.routing_regime == "moderately_skewed"
    assert rep_mod.hbm_traffic_warning is not None
    assert "overestimates" in rep_mod.hbm_traffic_warning

    # 5. Over-dispersed / anti-correlated routing where uniform underestimates HBM traffic by >= 1.25x,
    #    while scaffold_ceiling = min(256, 16 * 8) = 128 matches active_experts exactly (scale=1.0).
    disjoint = [[t * 8 + j for j in range(8)] for t in range(16)]
    rep_over = analyze_routing_histogram(disjoint, num_experts=256)
    assert rep_over.active_experts == 128
    assert rep_over.scaffold_ceiling_active_experts == 128
    assert math.isclose(rep_over.active_ratio_vs_scaffold_ceiling, 1.0, rel_tol=1e-12)
    assert rep_over.weight_read_scale_vs_uniform >= 1.25
    assert rep_over.hbm_traffic_warning is not None
    assert "underestimates" in rep_over.hbm_traffic_warning

    # 6. Exact single-expert Gini = (E - 1) / E, and 1D input parity with 2D input.
    all_one_2d = [[7] for _ in range(16)]
    all_one_1d = [7] * 16
    rep_2d = analyze_routing_histogram(all_one_2d, num_experts=64)
    rep_1d = analyze_routing_histogram(all_one_1d, num_experts=64, top_k=1)
    assert rep_2d == rep_1d
    assert math.isclose(rep_2d.gini_skew, 63.0 / 64.0, rel_tol=1e-12)
    assert math.isclose(rep_2d.uniform_expected_active_experts, 64.0 * (1.0 - (63.0 / 64.0) ** 16), rel_tol=1e-12)

    # 7. Sparse small batch uniform sampling should not falsely trigger skewed regime.
    sparse_uniform = [[0, 1], [2, 3], [4, 5], [6, 7]]
    rep_sparse = analyze_routing_histogram(sparse_uniform, num_experts=64)
    assert rep_sparse.routing_regime == "uniform"

    # 8. Invalid routing inputs rejected cleanly (including duplicate expert IDs within one token row).
    with pytest.raises(ValueError, match="invalid expert id"):
        analyze_routing_histogram([[0, 256]], num_experts=256)
    with pytest.raises(ValueError, match="invalid expert id"):
        analyze_routing_histogram([[True, 1]], num_experts=8)
    with pytest.raises(ValueError, match="ragged"):
        analyze_routing_histogram([[0, 1], [2]], num_experts=8)
    with pytest.raises(ValueError, match="cannot exceed"):
        analyze_routing_histogram([[0, 1, 2]], num_experts=2)
    with pytest.raises(ValueError, match="duplicate expert id"):
        analyze_routing_histogram([[0, 1, 0]], num_experts=16)
    with pytest.raises(ValueError, match="duplicate expert id"):
        analyze_routing_histogram([0, 1, 2, 2], num_experts=16, top_k=2)


@pytest.mark.tier0
def test_compare_logits_k3_analytical_identities_and_bug_detection() -> None:
    # 1. Exact closed-form 3-class categorical KL: P = [0.7, 0.2, 0.1], Q = [0.5, 0.3, 0.2].
    p_probs = [0.7, 0.2, 0.1]
    q_probs = [0.5, 0.3, 0.2]
    p_logits = [math.log(p) for p in p_probs]
    q_logits = [math.log(q) for q in q_probs]
    exact_kl = sum(p * math.log(p / q) for p, q in zip(p_probs, q_probs, strict=True))

    rep = compare_logits_k3(p_logits, q_logits, k3_kl_tol=0.1, k3_kl_max_tol=0.2)
    assert rep.passed is True
    assert rep.num_positions == 1
    assert rep.vocab_size == 3
    assert math.isclose(rep.k3_kl_mean, exact_kl, rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(rep.k3_kl, exact_kl, rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(rep.forward_kl_mean, exact_kl, rel_tol=1e-12, abs_tol=1e-15)
    assert rep.top1_agreement == 1.0
    assert rep.top5_overlap == 1.0

    # 2. Identical logits yield exact zero KL and cosine=1.0.
    ident = compare_logits_k3([p_logits, q_logits], [p_logits, q_logits])
    assert ident.passed is True
    assert ident.k3_kl_mean == 0.0
    assert ident.forward_kl_mean == 0.0
    assert ident.rel_l2 == 0.0
    assert ident.cosine == 1.0
    assert ident.max_abs == 0.0

    # 3. Softmax shift invariance: adding +42.5 to all logits leaves probabilities identical.
    shifted = [[x + 42.5 for x in p_logits]]
    rep_shift = compare_logits_k3([p_logits], shifted)
    assert rep_shift.passed is True
    assert rep_shift.k3_kl_mean <= 1e-13
    assert rep_shift.top1_agreement == 1.0

    # 4. Tiny perturbation inside Taylor branch (|u| <= 1e-4): strictly non-negative, zero cancellation.
    # For P=[0.7, 0.2, 0.1] and delta=[1e-5, -5e-6, -5e-6], Var_P(delta)=4.725e-11 and E_P[(delta-mu)^3]=-2.835e-16,
    # so exact KL = 0.5*Var_P + (1/6)*E_P[(delta-mu)^3] = 2.362495275e-11 (k3 retains full accuracy while naive
    # forward_kl loses ~5 digits to +/-1e-5 sign cancellation).
    tiny_q = [p_logits[0] + 1e-5, p_logits[1] - 5e-6, p_logits[2] - 5e-6]
    rep_tiny = compare_logits_k3(p_logits, tiny_q)
    assert rep_tiny.passed is True
    assert rep_tiny.k3_kl_mean > 0.0
    assert math.isclose(rep_tiny.k3_kl_mean, 2.362495275e-11, rel_tol=1e-8)
    assert math.isclose(rep_tiny.k3_kl_mean, rep_tiny.forward_kl_mean, rel_tol=1e-5)

    # 5. Extreme logit flip (+/-1000): must NOT overflow or produce NaN, exact KL = 2000.0.
    rep_extreme = compare_logits_k3([1000.0, -1000.0], [-1000.0, 1000.0])
    assert rep_extreme.passed is False
    assert rep_extreme.nan_or_inf_count == 0
    assert math.isfinite(rep_extreme.k3_kl_mean)
    assert math.isclose(rep_extreme.k3_kl_mean, 2000.0, rel_tol=1e-12)

    # 6. Codex v8 HC scenario: near-tied top-2 logits flip greedy argmax under tiny BF16-like noise,
    #    yet k3_kl stays tiny (<1e-6), so k3 gate PASSES instead of rejecting a valid speedup!
    tied_p = [[5.0002, 5.0000, -1.0, -2.0, -3.0, -4.0]]
    tied_q = [[4.9999, 5.0001, -1.001, -1.999, -3.001, -3.999]]
    rep_tied = compare_logits_k3(tied_p, tied_q, k3_kl_tol=1e-3, k3_kl_max_tol=1e-2)
    assert rep_tied.top1_agreement == 0.0
    assert rep_tied.k3_kl_mean < 1e-6
    assert rep_tied.passed is True

    # 7. Real numerical bugs fail cleanly: wrong scale, swapped rows, NaN/Inf.
    batch_p = [
        [4.0, 1.0, -2.0, -3.0, 0.5, -1.0],
        [-2.0, 0.0, 5.0, -1.0, 1.0, -3.0],
    ]
    wrong_scale = [[v * 1.5 for v in row] for row in batch_p]
    rep_scale = compare_logits_k3(batch_p, wrong_scale)
    assert rep_scale.passed is False
    assert any("k3_kl_mean" in r for r in rep_scale.failure_reasons)

    swapped_rows = [batch_p[1], batch_p[0]]
    rep_swap = compare_logits_k3(batch_p, swapped_rows)
    assert rep_swap.passed is False
    assert rep_swap.k3_kl_mean > 1.0

    nan_q = [[float("nan"), 1.0, -2.0, -3.0, 0.5, -1.0], list(batch_p[1])]
    rep_nan = compare_logits_k3(batch_p, nan_q)
    assert rep_nan.passed is False
    assert rep_nan.nan_or_inf_count == 1
    assert any("non-finite" in r for r in rep_nan.failure_reasons)

    # 8. Optional strict top1 / rel_l2 / cosine thresholds enforced when requested.
    rep_strict = compare_logits_k3(tied_p, tied_q, top1_agreement_tol=0.99)
    assert rep_strict.passed is False
    assert any("top1_agreement" in r for r in rep_strict.failure_reasons)

    # 9. Shape mismatch rejected cleanly.
    with pytest.raises(ValueError, match="shape mismatch"):
        compare_logits_k3([[1.0, 2.0]], [[1.0, 2.0, 3.0]])


@pytest.mark.tier0
def test_prefill_vs_decode_k3_kl_drift_tracking_and_offset() -> None:
    rng = random.Random(20260402)
    batch, steps, vocab = 2, 5, 16
    prefill_full = [
        [[rng.uniform(-3.0, 3.0) for _ in range(vocab)] for _ in range(steps + 3)]
        for _ in range(batch)
    ]

    # Clean decode matching prefill[offset=3 : offset=8] with tiny BF16-scale noise.
    decode_clean = [
        [
            [prefill_full[b][s + 3][v] + rng.uniform(-1e-3, 1e-3) for v in range(vocab)]
            for s in range(steps)
        ]
        for b in range(batch)
    ]
    rep_ok = evaluate_prefill_vs_decode_k3_kl(prefill_full, decode_clean, prefill_offset=3)
    assert rep_ok.passed is True
    assert rep_ok.num_steps == steps
    assert len(rep_ok.per_step_k3_kl) == steps
    assert rep_ok.overall.k3_kl_mean < 1e-5

    # Mismatched sequence length WITHOUT explicit prefill_offset must fail (no silent truncation).
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate_prefill_vs_decode_k3_kl(prefill_full, decode_clean)

    # Simulated stateful recurrence/KV drift growing linearly with decode step index.
    prefill_aligned = [[row for row in seq[3:]] for seq in prefill_full]
    decode_drifting = [
        [
            [
                prefill_aligned[b][s][v] + (0.04 * (s + 1) * (1.0 if v % 2 == 0 else -1.0))
                for v in range(vocab)
            ]
            for s in range(steps)
        ]
        for b in range(batch)
    ]
    rep_drift = evaluate_prefill_vs_decode_k3_kl(
        prefill_aligned,
        decode_drifting,
        k3_kl_tol=0.5,
        k3_kl_max_tol=1.0,
        max_drift_slope=1e-4,
    )
    assert rep_drift.passed is False
    assert rep_drift.drift_slope > 1e-3
    assert rep_drift.per_step_k3_kl[-1] > rep_drift.per_step_k3_kl[0]
    assert any("drift_slope" in r for r in rep_drift.failure_reasons)


@pytest.mark.tier0
def test_cli_offline_manifest_histogram_and_logits(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = _write_real_manifest(tmp_path / "cap")
    assert main(["manifest", str(manifest_path), "--json"]) == 0
    manifest_out = json.loads(capsys.readouterr().out)
    assert manifest_out["schema_version"] == CAPTURE_MANIFEST_SCHEMA
    assert manifest_out["calls"][0]["inputs"][0]["stride"] == [65536, 256, 1]

    hist_path = tmp_path / "routing.json"
    hist_path.write_text(
        json.dumps({"topk_ids": [[0, 1, 2, 3] for _ in range(32)]}),
        encoding="utf-8",
    )
    assert main(["histogram", str(hist_path), "--num-experts", "64", "--json"]) == 0
    hist_out = json.loads(capsys.readouterr().out)
    assert hist_out["active_experts"] == 4
    assert hist_out["scaffold_ceiling_active_experts"] == 64
    assert math.isclose(hist_out["active_ratio_vs_scaffold_ceiling"], 4.0 / 64.0, rel_tol=1e-12)
    assert math.isclose(hist_out["weight_read_scale_vs_scaffold_ceiling"], 4.0 / 64.0, rel_tol=1e-12)
    assert hist_out["routing_regime"] == "highly_concentrated"
    assert hist_out["hbm_traffic_warning"] is not None

    paired_logits = tmp_path / "paired_logits.json"
    paired_logits.write_text(
        json.dumps({
            "prefill": [[[3.0, 0.5, -1.0, -2.0], [0.2, 2.5, -0.5, -1.5]]],
            "decode_ok": [[[3.001, 0.499, -1.001, -2.0], [0.201, 2.499, -0.5, -1.501]]],
            "decode_bad": [[[-3.0, 0.5, 4.0, -2.0], [0.2, -2.5, 3.5, -1.5]]],
            "sat_ref": [[100.0, 0.0, 0.0, 0.0]],
            "sat_scaled": [[200.0, 0.0, 0.0, 0.0]],
        }),
        encoding="utf-8",
    )
    assert (
        main([
            "logits",
            str(paired_logits),
            "--ref-key",
            "prefill",
            "--cand-key",
            "decode_ok",
            "--prefill-vs-decode",
            "--json",
        ])
        == 0
    )
    ok_out = json.loads(capsys.readouterr().out)
    assert ok_out["passed"] is True
    assert ok_out["num_steps"] == 2

    assert (
        main([
            "logits",
            str(paired_logits),
            "--ref-key",
            "prefill",
            "--cand-key",
            "decode_bad",
            "--json",
        ])
        == 1
    )
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["passed"] is False

    # Saturated logits scaled by 2x have ~0 KL, so --max-k3 alone passes, while --max-rel-l2 catches it!
    assert (
        main([
            "logits",
            str(paired_logits),
            "--ref-key",
            "sat_ref",
            "--cand-key",
            "sat_scaled",
            "--max-k3",
            "1e-3",
            "--json",
        ])
        == 0
    )
    sat_kl_only = json.loads(capsys.readouterr().out)
    assert sat_kl_only["passed"] is True
    assert sat_kl_only["rel_l2"] == pytest.approx(1.0)

    assert (
        main([
            "logits",
            str(paired_logits),
            "--ref-key",
            "sat_ref",
            "--cand-key",
            "sat_scaled",
            "--max-k3",
            "1e-3",
            "--max-rel-l2",
            "0.05",
            "--json",
        ])
        == 1
    )
    sat_rel_l2 = json.loads(capsys.readouterr().out)
    assert sat_rel_l2["passed"] is False
    assert any("rel_l2" in r for r in sat_rel_l2["failure_reasons"])

    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules


@dataclass(frozen=True)
class _AttnMetadata:
    slot_mapping: Any
    kv_cache_view: Any
    num_prefill_tokens: int
    is_decode: bool


class _AttnMetadataAdapter:
    def can_handle(self, obj: Any) -> bool:
        return isinstance(obj, _AttnMetadata)

    def to_payload(self, obj: Any) -> Mapping[str, Any]:
        assert isinstance(obj, _AttnMetadata)
        return {
            "slot_mapping": obj.slot_mapping,
            "kv_cache_view": obj.kv_cache_view,
            "num_prefill_tokens": obj.num_prefill_tokens,
            "is_decode": obj.is_decode,
        }

    def from_payload(self, payload: Mapping[str, Any]) -> _AttnMetadata:
        return _AttnMetadata(
            slot_mapping=payload["slot_mapping"],
            kv_cache_view=payload["kv_cache_view"],
            num_prefill_tokens=int(payload["num_prefill_tokens"]),
            is_decode=bool(payload["is_decode"]),
        )


_PICKLE_PROBE_EXECUTED: list[bool] = []


def _record_pickle_probe() -> dict[str, str]:
    _PICKLE_PROBE_EXECUTED.append(True)
    return {"executed": "yes"}


class _UnsafePicklePayload:
    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return (_record_pickle_probe, ())


@pytest.mark.tier0
def test_capture_adapter_protocol_and_storage_offset_meta() -> None:
    adapter = _AttnMetadataAdapter()
    assert isinstance(adapter, CaptureAdapter)
    meta = TensorMeta(
        name="v_view",
        shape=(8, 16),
        stride=(32, 1),
        dtype="torch.bfloat16",
        device="npu:0",
        is_contiguous=False,
        numel=128,
        nbytes=256,
        storage_offset=16,
    )
    rt = TensorMeta.from_dict(meta.to_dict())
    assert rt == meta
    assert rt.storage_offset == 16
    with pytest.raises(ValueError, match="storage_offset"):
        TensorMeta("x", (4,), (1,), "torch.float32", "cpu", True, 4, 16, storage_offset=-1)
    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="requires PyTorch for tensor capture/replay verification",
)
def test_torch_cpu_prehook_aliasing_weights_only_adapter_and_chunked_k3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    # 1. P0-13: Pre-hook captures pre-mutation inputs & independent CPU storages isolate baseline/candidate.
    class _InPlaceKvUpdate(torch.nn.Module):
        def forward(self, kv: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
            kv.add_(delta)
            return kv

    kv_init = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    delta = torch.tensor([[0.5, -1.0], [2.0, 0.25]], dtype=torch.float32)
    expected_out = kv_init + delta
    kv_live = kv_init.clone()

    cap_inplace = tmp_path / "inplace_cap"
    inplace_mod = _InPlaceKvUpdate()
    with capture_module_calls(inplace_mod, cap_inplace, max_calls=1, name="inplace_kv") as recs:
        out_live = inplace_mod(kv_live, delta)
        assert torch.equal(out_live, expected_out)
    assert len(recs) == 1

    # Verify payload is strictly weights_only=True loadable.
    loaded_raw = torch.load(cap_inplace / "call_000.pt", map_location="cpu", weights_only=True)
    assert isinstance(loaded_raw, dict)
    assert len(loaded_raw["storages"]) == 2

    # Valid replay passes: baseline mutates its copy in place, candidate sees untouched pre-mutation kv_init.
    rep_ok = replay_captured_call(
        cap_inplace / "manifest.json",
        0,
        baseline_fn=lambda kv, d: kv.add_(d),
        candidate_fn=lambda kv, d: kv + d,
        device="cpu",
    )
    assert rep_ok.passed is True
    assert rep_ok.baseline_verified is True

    # A no-op candidate MUST FAIL on CPU (proves baseline's in-place mutation never leaked into candidate).
    rep_noop = replay_captured_call(
        cap_inplace / "manifest.json",
        0,
        baseline_fn=lambda kv, d: kv.add_(d),
        candidate_fn=lambda kv, d: kv,
        device="cpu",
    )
    assert rep_noop.passed is False
    assert rep_noop.baseline_verified is True

    # 2. P0-13: Overlapping storage alias preservation across inputs + independence between base and cand.
    class _AliasedViewsOp(torch.nn.Module):
        def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
            first[4:10].add_(100.0)
            return second.clone()

    backing = torch.arange(16, dtype=torch.float32)
    view_a = backing[:10]
    view_b = backing[4:14]
    cap_alias = tmp_path / "alias_cap"
    alias_mod = _AliasedViewsOp()
    with capture_module_calls(alias_mod, cap_alias, max_calls=1, name="alias_views"):
        _ = alias_mod(view_a, view_b)

    observed_ptrs: dict[str, tuple[int, int, int, int]] = {}

    def _base_alias(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        observed_ptrs["base"] = (
            a.untyped_storage().data_ptr(),
            b.untyped_storage().data_ptr(),
            a.storage_offset(),
            b.storage_offset(),
        )
        a[4:10].add_(100.0)
        return b.clone()

    def _cand_alias(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        observed_ptrs["cand"] = (
            a.untyped_storage().data_ptr(),
            b.untyped_storage().data_ptr(),
            a.storage_offset(),
            b.storage_offset(),
        )
        a[4:10].add_(100.0)
        return b.clone()

    rep_alias = replay_captured_call(
        cap_alias / "manifest.json",
        0,
        baseline_fn=_base_alias,
        candidate_fn=_cand_alias,
        device="cpu",
    )
    assert rep_alias.passed is True
    assert rep_alias.strides_preserved is True
    assert rep_alias.baseline_verified is True
    assert observed_ptrs["base"][0] == observed_ptrs["base"][1]
    assert observed_ptrs["cand"][0] == observed_ptrs["cand"][1]
    assert observed_ptrs["base"][0] != observed_ptrs["cand"][0]
    assert observed_ptrs["base"][2:] == (0, 4)
    assert observed_ptrs["cand"][2:] == (0, 4)

    # 3. P0-13: Wrong baseline on Identity capture FAILS before certifying candidate_fn.
    cap_id = tmp_path / "identity_cap"
    id_mod = torch.nn.Identity()
    sample = torch.randn(4, 8, dtype=torch.float32)
    with capture_module_calls(id_mod, cap_id, max_calls=1, name="identity"):
        _ = id_mod(sample)
    cand_called: list[bool] = []

    def _cand_should_not_certify(x: torch.Tensor) -> torch.Tensor:
        cand_called.append(True)
        return x + x

    rep_wrong_base = replay_captured_call(
        cap_id / "manifest.json",
        0,
        baseline_fn=lambda x: x * 2.0,
        candidate_fn=_cand_should_not_certify,
        device="cpu",
    )
    assert rep_wrong_base.passed is False
    assert rep_wrong_base.baseline_verified is False
    assert any("baseline output does not reproduce captured reference output" in r for r in rep_wrong_base.failure_reasons)
    assert cand_called == []

    # 4. P0-14: Arbitrary pickle __reduce__ payload rejected by weights_only=True without executing.
    _PICKLE_PROBE_EXECUTED.clear()
    evil_pt = tmp_path / "evil_artifact.pt"
    evil_pt.write_bytes(pickle.dumps(_UnsafePicklePayload()))
    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        _load_artifact_data(evil_pt)
    assert _PICKLE_PROBE_EXECUTED == []

    evil_manifest_dir = tmp_path / "evil_cap"
    evil_manifest = _write_real_manifest(evil_manifest_dir, payload_bytes=evil_pt.read_bytes())
    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        replay_captured_call(
            evil_manifest,
            0,
            baseline_fn=lambda x, **kw: x,
            candidate_fn=lambda x, **kw: x,
            device="cpu",
        )
    assert _PICKLE_PROBE_EXECUTED == []

    # 5. P1-31: CaptureAdapter round-trip for engine-specific metadata object.
    class _EngineAttnOp(torch.nn.Module):
        def forward(self, hidden: torch.Tensor, meta: _AttnMetadata) -> torch.Tensor:
            scale = 1.0 if meta.is_decode else float(meta.num_prefill_tokens)
            selected = meta.kv_cache_view.index_select(0, meta.slot_mapping)
            return hidden + selected * scale

    pool = torch.randn((8, 2, 4), dtype=torch.float32)
    kv_view = pool[:, 1]  # non-contiguous with storage_offset=4
    slots = torch.tensor([0, 3, 5], dtype=torch.int64)
    hidden = torch.randn((3, 4), dtype=torch.float32)
    meta_obj = _AttnMetadata(slot_mapping=slots, kv_cache_view=kv_view, num_prefill_tokens=3, is_decode=False)

    cap_adapter = tmp_path / "adapter_cap"
    adapter = _AttnMetadataAdapter()
    attn_mod = _EngineAttnOp()
    with capture_module_calls(attn_mod, cap_adapter, max_calls=1, name="engine_attn", adapters=(adapter,)):
        _ = attn_mod(hidden, meta_obj)

    rep_adapter = replay_captured_call(
        cap_adapter / "manifest.json",
        0,
        baseline_fn=lambda h, m: h + m.kv_cache_view.index_select(0, m.slot_mapping) * float(m.num_prefill_tokens),
        candidate_fn=lambda h, m: h + m.kv_cache_view[m.slot_mapping] * float(m.num_prefill_tokens),
        device="cpu",
        adapters=(adapter,),
    )
    assert rep_adapter.passed is True
    assert rep_adapter.strides_preserved is True
    assert rep_adapter.baseline_verified is True

    with pytest.raises(ValueError, match="CaptureAdapter"):
        replay_captured_call(
            cap_adapter / "manifest.json",
            0,
            baseline_fn=lambda h, m: h,
            candidate_fn=lambda h, m: h,
            device="cpu",
        )

    # 6. P1-17: Chunked compare_logits_k3 matches full-batch calculation on contiguous & non-contiguous tensors.
    gen = torch.Generator(device="cpu").manual_seed(20260409)
    p_full = torch.randn((3, 25, 64), generator=gen, dtype=torch.float32)
    q_full = p_full + torch.randn((3, 25, 64), generator=gen, dtype=torch.float32) * 0.02
    rep_big = compare_logits_k3(p_full, q_full, chunk_positions=1024)
    rep_small = compare_logits_k3(p_full, q_full, chunk_positions=7)
    assert math.isclose(rep_big.k3_kl_mean, rep_small.k3_kl_mean, rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(rep_big.k3_kl_max, rep_small.k3_kl_max, rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(rep_big.rel_l2, rep_small.rel_l2, rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(rep_big.cosine, rep_small.cosine, rel_tol=1e-6, abs_tol=1e-9)
    assert rep_big.top1_agreement == rep_small.top1_agreement
    assert rep_big.top5_overlap == rep_small.top5_overlap

    # Non-contiguous sliced tensors match contiguous clones identically under chunking.
    p_slice = p_full[:, 3:21, :]
    q_slice = q_full[:, 3:21, :]
    assert not p_slice.is_contiguous()
    rep_nc = compare_logits_k3(p_slice, q_slice, chunk_positions=5)
    rep_c = compare_logits_k3(p_slice.contiguous(), q_slice.contiguous(), chunk_positions=5)
    assert math.isclose(rep_nc.k3_kl_mean, rep_c.k3_kl_mean, rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(rep_nc.rel_l2, rep_c.rel_l2, rel_tol=1e-6, abs_tol=1e-9)


@pytest.mark.live_npu
@pytest.mark.skipif(
    os.environ.get("MINDIE_LIVE_NPU") != "1",
    reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target",
)
@pytest.mark.case_timeout(90)
def test_live_npu_capture_replay_routing_and_logits_k3(tmp_path: Path) -> None:
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    assert visible, "ASCEND_RT_VISIBLE_DEVICES must be bound by the active lease"

    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()

    # 1. Non-contiguous interleaved stride [64, 2, 128, 256] view capture + stride-exact replay.
    class _InterleavedKvOp(torch.nn.Module):
        def forward(self, k_view: torch.Tensor, *, scale: float = 0.5) -> torch.Tensor:
            return (k_view * scale).sum(dim=1)

    mod = _InterleavedKvOp()
    pool = torch.randn((64, 2, 128, 256), device="npu", dtype=torch.bfloat16)
    k_view = pool[:, 0]  # shape=(64, 128, 256), stride=(65536, 256, 1), is_contiguous=False
    assert not k_view.is_contiguous()
    assert tuple(k_view.stride()) == (65536, 256, 1)

    cap_dir = tmp_path / "live_capture"
    with capture_module_calls(mod, cap_dir, max_calls=2, save_tensors=True, name="interleaved_kv") as recs:
        _ = mod(k_view, scale=0.25)
    assert len(recs) == 1
    assert recs[0].inputs[0].stride == (65536, 256, 1)
    assert recs[0].inputs[0].is_contiguous is False

    # Verify hook detached cleanly (extra call does not mutate manifest).
    _ = mod(k_view, scale=0.25)
    manifest = load_captured_manifest(cap_dir / "manifest.json", verify_sha256=True)
    assert len(manifest.calls) == 1

    parity_ok = replay_captured_call(
        cap_dir / "manifest.json",
        0,
        baseline_fn=lambda x, scale=0.5: (x * scale).sum(dim=1),
        candidate_fn=lambda x, scale=0.5: (x.float() * scale).sum(dim=1).to(x.dtype),
        device="npu",
    )
    assert parity_ok.passed is True
    assert parity_ok.strides_preserved is True
    assert parity_ok.baseline_verified is True
    assert parity_ok.input_metas[0].stride == (65536, 256, 1)
    assert parity_ok.input_metas[0].is_contiguous is False

    # 1b. P0-14: captured .pt payload loads strictly with weights_only=True.
    raw_pt = torch.load(cap_dir / "call_000.pt", map_location="cpu", weights_only=True)
    assert isinstance(raw_pt, dict)
    assert len(raw_pt["storages"]) == 1

    # 1c. P0-13: In-place KV mutation captured by pre-hook + aliased (k_view, v_view) storage preserved on NPU.
    class _InPlaceKvPair(torch.nn.Module):
        def forward(self, k_v: torch.Tensor, v_v: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
            k_v.add_(delta)
            return k_v + v_v

    pair_pool = torch.randn((16, 2, 64, 128), device="npu", dtype=torch.bfloat16)
    pair_delta = torch.full((16, 64, 128), 0.125, device="npu", dtype=torch.bfloat16)
    cap_pair = tmp_path / "live_inplace_alias"
    pair_mod = _InPlaceKvPair()
    with capture_module_calls(pair_mod, cap_pair, max_calls=1, name="inplace_kv_pair"):
        _ = pair_mod(pair_pool[:, 0], pair_pool[:, 1], pair_delta)

    npu_ptrs: dict[str, tuple[int, int, int, int]] = {}

    def _npu_base_pair(k_v: torch.Tensor, v_v: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        npu_ptrs["base"] = (
            k_v.untyped_storage().data_ptr(),
            v_v.untyped_storage().data_ptr(),
            k_v.storage_offset(),
            v_v.storage_offset(),
        )
        k_v.add_(d)
        return k_v + v_v

    def _npu_cand_pair(k_v: torch.Tensor, v_v: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        npu_ptrs["cand"] = (
            k_v.untyped_storage().data_ptr(),
            v_v.untyped_storage().data_ptr(),
            k_v.storage_offset(),
            v_v.storage_offset(),
        )
        return (k_v + d) + v_v

    rep_pair = replay_captured_call(
        cap_pair / "manifest.json",
        0,
        baseline_fn=_npu_base_pair,
        candidate_fn=_npu_cand_pair,
        device="npu",
    )
    assert rep_pair.passed is True
    assert rep_pair.strides_preserved is True
    assert rep_pair.baseline_verified is True
    assert npu_ptrs["base"][0] == npu_ptrs["base"][1]
    assert npu_ptrs["cand"][0] == npu_ptrs["cand"][1]
    assert npu_ptrs["base"][0] != npu_ptrs["cand"][0]
    assert npu_ptrs["base"][2:] == (0, 64 * 128)
    assert npu_ptrs["cand"][2:] == (0, 64 * 128)

    # 1d. P0-13: Wrong baseline on Identity capture rejected on NPU.
    cap_id_npu = tmp_path / "live_identity"
    id_mod_npu = torch.nn.Identity()
    with capture_module_calls(id_mod_npu, cap_id_npu, max_calls=1, name="live_identity"):
        _ = id_mod_npu(k_view)
    rep_wrong_npu = replay_captured_call(
        cap_id_npu / "manifest.json",
        0,
        baseline_fn=lambda x: x * 2.0,
        candidate_fn=lambda x: x + x,
        device="npu",
    )
    assert rep_wrong_npu.passed is False
    assert rep_wrong_npu.baseline_verified is False

    # 1e. P1-31: CaptureAdapter round-trip with live NPU tensors.
    class _NpuAttnOp(torch.nn.Module):
        def forward(self, hidden: torch.Tensor, meta: _AttnMetadata) -> torch.Tensor:
            return hidden + meta.kv_cache_view.index_select(0, meta.slot_mapping)

    small_pool = torch.randn((8, 2, 16), device="npu", dtype=torch.bfloat16)
    npu_meta = _AttnMetadata(
        slot_mapping=torch.tensor([1, 4, 6], device="npu", dtype=torch.int64),
        kv_cache_view=small_pool[:, 1],
        num_prefill_tokens=3,
        is_decode=True,
    )
    npu_hidden = torch.randn((3, 16), device="npu", dtype=torch.bfloat16)
    npu_adapter = _AttnMetadataAdapter()
    cap_npu_adapter = tmp_path / "live_adapter"
    npu_attn_mod = _NpuAttnOp()
    with capture_module_calls(
        npu_attn_mod, cap_npu_adapter, max_calls=1, name="npu_attn_meta", adapters=(npu_adapter,)
    ):
        _ = npu_attn_mod(npu_hidden, npu_meta)
    rep_npu_adapter = replay_captured_call(
        cap_npu_adapter / "manifest.json",
        0,
        baseline_fn=lambda h, m: h + m.kv_cache_view.index_select(0, m.slot_mapping),
        candidate_fn=lambda h, m: h + m.kv_cache_view[m.slot_mapping],
        device="npu",
        adapters=(npu_adapter,),
    )
    assert rep_npu_adapter.passed is True
    assert rep_npu_adapter.strides_preserved is True
    assert rep_npu_adapter.baseline_verified is True

    # 2. Live NPU MoE routing histogram: uniform vs Zipf/concentrated [128, 8] / 256.
    gen = torch.Generator(device="cpu").manual_seed(20260403)
    unif_scores = torch.rand((128, 256), generator=gen).to("npu")
    unif_ids = torch.topk(unif_scores, k=8, dim=-1).indices
    rep_unif = analyze_routing_histogram(unif_ids, num_experts=256)
    assert rep_unif.routing_regime == "uniform"
    assert rep_unif.scaffold_ceiling_active_experts == 256

    ranks = torch.arange(1, 257, dtype=torch.float32)
    zipf_weights = 1.0 / (ranks**1.8)
    zipf_probs = zipf_weights / zipf_weights.sum()
    zipf_ids = torch.multinomial(zipf_probs.expand(128, -1), num_samples=8, replacement=False, generator=gen).to("npu")
    rep_zipf = analyze_routing_histogram(zipf_ids, num_experts=256)
    assert rep_zipf.routing_regime == "highly_concentrated"
    assert rep_zipf.active_experts < rep_unif.active_experts
    assert rep_zipf.gini_skew > rep_unif.gini_skew
    assert rep_zipf.hbm_traffic_warning is not None

    # 3. Live NPU [16, 4, 32000] logits: chunked BF16 vs FP32 PASS (<1e-4) vs real bugs FAIL (<2s).
    logits_fp32 = (torch.randn((16, 4, 32000), generator=gen) * 2.0).to("npu")
    logits_bf16 = logits_fp32.to(torch.bfloat16)
    torch.npu.synchronize()

    t0 = time.monotonic()
    rep_bf16 = compare_logits_k3(logits_fp32, logits_bf16, chunk_positions=16)
    rep_bf16_wide = compare_logits_k3(logits_fp32, logits_bf16, chunk_positions=64)
    rep_scale_bug = compare_logits_k3(logits_fp32, logits_fp32 * 1.35, chunk_positions=16)
    rep_perm_bug = compare_logits_k3(logits_fp32, torch.roll(logits_fp32, shifts=1, dims=0), chunk_positions=16)
    nan_logits = logits_bf16.clone()
    nan_logits[0, 0, 0] = float("nan")
    rep_nan_bug = compare_logits_k3(logits_fp32, nan_logits, chunk_positions=16)
    elapsed_s = time.monotonic() - t0

    assert rep_bf16.passed is True
    assert rep_bf16.k3_kl_mean < 1e-4
    assert math.isclose(rep_bf16.k3_kl_mean, rep_bf16_wide.k3_kl_mean, rel_tol=1e-6, abs_tol=1e-9)
    assert rep_scale_bug.passed is False
    assert rep_perm_bug.passed is False
    assert rep_nan_bug.passed is False and rep_nan_bug.nan_or_inf_count == 1
    assert elapsed_s < 2.0
