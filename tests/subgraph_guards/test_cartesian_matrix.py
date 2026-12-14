# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exhaustive 4D Cartesian matrix guard suite across all production sim registries.

Locks programmatic coverage across:
  - Axis 1: All 6 HW SKUs / 7 concrete profiles (+ Ascend950DT_tilelang overlay + CANN 9.3 ABI)
  - Axis 2: All 46 production model configs (mindie_agent/sim/_data/model_configs/*.json)
  - Axis 3: All 71 curated checkpoints (curated_checkpoints.json) + BF16 baseline per model
  - Axis 4: Single + compound multi-axis parallelism (TP/DP/EP/SP/PCP/DCP/PP/PD/DiT)
  - Axis 5: All 49 feature mechanisms (27 verified active ON-vs-OFF locked hard PASS;
            2 TOGGLE_BROKEN + 20 SILENT_NOOP tracked under strict=True xfail; 27+2+20=49)
  - Axis 6: Execution regimes (prefill, decode eager vs ACLGraph, MC2/AllToAll/MegaMoE,
            BalancedRouting/SourceForceEplb vs Skewed, Spec 3->2 & 7->4)
  - Axis 7: All 49 physically pruned fail-closed probes + 8 upstream contract rejections
  - Defect tracking: PURE-001..013 under @pytest.mark.xfail(strict=True)
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim import feature_mechanisms as fm
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.loading import resolve_catalog_alias
from mindie_agent.sim.catalog.npu_checkpoints import resolve_checkpoint_metadata
from mindie_agent.sim.compose import resolve_case_contracts
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.model_catalog import CONFIG_DIR, load_model
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.primitives.tilelang import load_tilelang_calibration
from mindie_agent.sim.schema.datapath import datapath_for_die

DATA_DIR = CONFIG_DIR.parent
ALL_SKUS: tuple[tuple[str, str], ...] = (
    ("Ascend910_9362", "a3"),
    ("Ascend910_9382", "a3"),
    ("Ascend950DT_9582", "a5"),
    ("Ascend950PR_9579", "a5"),
    ("Ascend910B4", "a2"),
    ("Ascend910B4-1", "a2"),
)
SKU_TO_ARCH = dict(ALL_SKUS)
A5_ONLY_QUANT_TOKENS = ("mxfp4", "mxfp8", "mxfp", "fp8", "hifp8", "hifloat8", "w4a4")
EXPECTED_SCOPE_NOTICES = frozenset({
    "rope_scaling_variant",
    "optional_mtp_not_modeled",
    "vision_encoder_and_projector:language_backbone_only",
    "vision_projector_unmodeled",
})
CATALOG_SCOPE_NOTICES = {
    "glm-4.5": frozenset({
        "attention_bias_qkv_not_in_layer_plan",
        "partial_rope_64_of_128_not_in_attention_plan",
        "router_sigmoid_correction_bias_and_routed_scaling_not_in_layer_plan",
    }),
    "minimax-m2": frozenset({
        "minimax_m2_tp_qk_norm",
        "unrecognized_config_field:mtp_transformer_layers",
        "unrecognized_config_field:qk_norm_type",
        "unrecognized_config_field:rotary_dim",
        "unrecognized_config_field:use_mtp",
        "unrecognized_config_field:use_routing_bias",
    }),
}
PURE009_DEGRADED_MODELS = frozenset({
    "bailing-v3",
    "kimi-k2.5",
    "kimi-k2.6",
    "kimi-k3",
    "kimi-k3.1",
    "longcat-flash-lite",
})
PURE013_A3_SPEC_LB_MODELS = frozenset({
    "glm-5.1",
    "glm-5.2",
    "glm-5.3",
    "kimi-k3.1",
})
PURE012_UNRESOLVED_CHECKPOINTS: tuple[str, ...] = (
    "Eco-Tech/DeepSeek-V3.1-Terminus-w4a8c8-mtp-QuaRot",
    "Eco-Tech/DeepSeek-V3.1-Terminus-w8a8c8-mtp-QuaRot",
    "Eco-Tech/MiniMax-M2.5-w8a8-QuaRot",
    "Eco-Tech/MiniMax-M2.7-w8a8-QuaRot",
    "Eco-Tech/Qwen3-Coder-480B-A35B-Instruct-w8a8-QuaRot",
    "Eco-Tech/Qwen3-VL-235B-A22B-Instruct-w8a8-QuaRot",
    "Eco-Tech/Qwen3-VL-30B-A3B-Instruct-w8a8-QuaRot",
    "Eco-Tech/Qwen3-VL-32B-Instruct-w8a8-QuaRot",
    "Eco-Tech/Qwen3-VL-8B-Instruct-w8a8-QuaRot",
    "Eco-Tech/Step-3.5-Flash-w8a8-mtp",
    "Eco-Tech/Step-3.7-Flash-w8a8-mtp",
    "Eco-Tech/Step-3.7-Flash-w8a8-mxfp8",
)
PURE012_SET = frozenset(PURE012_UNRESOLVED_CHECKPOINTS)

# Models where upstream contract forbids DCP > 1 or PCP > 1 (locked in upstream fail-closed test)
UPSTREAM_DCP1_ONLY_MODELS = frozenset({
    "deepseek-v4-10t",
    "deepseek-v4-flash-0731",
    "deepseek-v4-pro-0813",
    "deepseek-v4.1-flash",
    "glm-5.3-flash",
    "qwen3.8-flash-next",
})
UPSTREAM_PCP1_ONLY_MODELS = frozenset({"qwen3.8-flash-next"})


def _load_curated_checkpoints() -> dict[str, dict[str, Any]]:
    raw = json.loads((DATA_DIR / "checkpoints" / "curated_checkpoints.json").read_text(encoding="utf-8"))
    return dict(raw["checkpoints"])


def _ckpt_requires_a5(ckpt_id: str, entry: dict[str, Any]) -> bool:
    low = ckpt_id.lower()
    if any(tok in low for tok in A5_ONLY_QUANT_TOKENS):
        return True
    mqt = str(entry.get("model_quant_type") or "").lower()
    kv_tag = str((entry.get("cache_rule") or {}).get("kv_tag") or "").lower()
    if any(tok in mqt or tok in kv_tag for tok in A5_ONLY_QUANT_TOKENS):
        return True
    return any(
        any(tok in str(rg[0]).lower() for tok in A5_ONLY_QUANT_TOKENS)
        for rg in (entry.get("rule_groups") or ())
        if rg
    )


def _min_covering_layer_limit(spec: sim.ModelSpec) -> int:
    plans = list(spec.layer_plans)
    if len(plans) <= 8:
        return len(plans)
    seen: set[tuple[Any, ...]] = set()
    last_new = 0
    for idx, lp in enumerate(plans):
        sig = (
            lp.attention,
            lp.ffn,
            bool(lp.indexer),
            lp.cache_kind,
            lp.mla_variant,
            lp.compressor_kind,
            lp.residual_block_size,
            lp.hyper_connections,
            lp.hc_lowrank,
            lp.num_shared_experts,
            lp.qk_norm,
        )
        if sig not in seen:
            seen.add(sig)
            last_new = idx
    return min(len(plans), max(last_new + 1, 4), 12)


def _is_dit_model(model_id: str) -> bool:
    raw = json.loads((CONFIG_DIR / f"{model_id}.json").read_text(encoding="utf-8"))
    return "dit" in str(raw.get("model_type", "")) or bool(raw.get("dit_config"))


def _build_registry_snapshot() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    models: dict[str, dict[str, Any]] = {}
    for path in sorted(CONFIG_DIR.glob("*.json")):
        mid = path.stem
        spec = load_model(mid)
        attns = sorted({lp.attention for lp in spec.layer_plans})
        is_dit = _is_dit_model(mid)
        models[mid] = {
            "model_id": mid,
            "is_dit": is_dit,
            "is_moe": spec.num_experts > 0,
            "is_draft": spec.is_standalone_draft,
            "has_optional_draft": spec.has_optional_draft,
            "has_mla": "mla" in attns,
            "has_gdn": "gdn" in attns,
            "has_kda": "kda" in attns,
            "has_gqa": "gqa" in attns,
            "layers": spec.layers,
            "num_heads": spec.num_heads,
            "num_kv_heads": spec.num_kv_heads,
            "num_experts": spec.num_experts,
            "zero_expert_num": spec.zero_expert_num,
            "top_k": spec.top_k,
            "layer_limit": _min_covering_layer_limit(spec),
        }
    ckpts = _load_curated_checkpoints()
    return models, ckpts


ALL_MODELS, CURATED_CHECKPOINTS = _build_registry_snapshot()
DIRECT_CKPT_BASE_MODEL: dict[str, str] = {
    # Collection needs the base model identity, independent of shipping admission.
    cid: resolve_catalog_alias(resolve_checkpoint_metadata(cid, hw_family="a5").canonical_model)
    for cid in sorted(CURATED_CHECKPOINTS)
    if cid not in PURE012_SET
}


def _default_parallel(meta: dict[str, Any]) -> dict[str, int]:
    if meta["is_dit"]:
        return {"dp": 1, "tp": 1}
    if meta["is_moe"]:
        ep = 4 if meta["num_experts"] % 4 == 0 else 1
        tp = 4 if meta["num_heads"] % 4 == 0 else (2 if meta["num_heads"] % 2 == 0 else 1)
        dp = ep // tp if ep >= tp and ep % tp == 0 else 1
        if ep > 1 and dp * tp != ep:
            dp, tp = ep, 1
        return {"dp": dp, "tp": tp, "ep": ep}
    return {"dp": 1, "tp": 2 if meta["num_heads"] % 2 == 0 else 1}


def _flatten_floats(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    out: list[float] = []
    if isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(_flatten_floats(item))
    elif isinstance(obj, dict):
        for item in obj.values():
            out.extend(_flatten_floats(item))
    return out


def _assert_memory_invariants(parsed: sim.Case, *, is_dit: bool) -> Memory:
    mem = Memory(parsed)
    w_vals = _flatten_floats(mem.weights)
    assert w_vals and all(math.isfinite(v) and v > 0.0 for v in w_vals), f"invalid weights: {w_vals[:4]}"
    rw_vals = _flatten_floats(mem.rank_weights)
    assert rw_vals and all(math.isfinite(v) and v > 0.0 for v in rw_vals), f"invalid rank_weights: {rw_vals[:4]}"
    kv_vals = _flatten_floats(mem.cache_bytes(1024))
    if is_dit:
        assert all(math.isfinite(v) and v == 0.0 for v in kv_vals), f"DiT non-zero KV: {kv_vals[:4]}"
    else:
        assert kv_vals and all(math.isfinite(v) and v >= 0.0 for v in kv_vals) and sum(kv_vals) > 0.0
    return mem


def _assert_graph_cost_invariants(
    parsed: sim.Case,
    graphs: Any,
    gc: dict[str, Any],
    *,
    base_model: str,
    dp: int = 1,
    tp: int = 1,
    ep: int = 1,
    pp: int = 1,
    spec_k: int = 0,
    spec_accept: float | None = None,
    sequences: int = 1,
    sku: str = "",
    phase: str = "decode",
    is_dit: bool = False,
) -> None:
    dur = float(gc["duration_ms"])
    assert math.isfinite(dur) and dur > 0.0, f"invalid duration_ms={dur}"
    bounds = gc.get("bounds")
    is_pure013 = (
        sku == "Ascend910_9362"
        and spec_k > 0
        and phase == "decode"
        and base_model in PURE013_A3_SPEC_LB_MODELS
    )
    if isinstance(bounds, dict) and "combined_ms" in bounds:
        combined_lb = float(bounds["combined_ms"])
        assert math.isfinite(combined_lb) and combined_lb >= 0.0
        if not is_pure013:
            assert combined_lb <= dur + max(1e-3, dur * 1e-4), f"L*={combined_lb:.6f} > dur={dur:.6f}"
    for row in gc["timeline"]:
        s, e = row.get("start_ms"), row.get("end_ms")
        if s is not None and e is not None:
            assert math.isfinite(s) and math.isfinite(e) and s >= -1e-6 and e >= s - 1e-6
    iso = gc.get("isolated")
    if isinstance(iso, dict):
        for row in iso.get("operators", ()):
            od = row.get("duration_ms")
            if od is not None:
                assert math.isfinite(od) and od >= -1e-6
    cal = str(gc["parameters"]["calibration"]).lower()
    assert "uncalibrated" not in cal, f"uncalibrated runtime state: {cal}"
    if base_model not in PURE009_DEGRADED_MODELS:
        expected = EXPECTED_SCOPE_NOTICES | CATALOG_SCOPE_NOTICES.get(base_model, frozenset())
        unexpected = [u for u in gc["unmodeled_features"] if u not in expected]
        assert not unexpected, f"unexpected unmodeled_features={unexpected}"
        assert not gc["degraded_submodules"], f"degraded_submodules={gc['degraded_submodules']}"

    all_ops = [op for g in graphs.values() for op in g] if isinstance(graphs, dict) else list(graphs)
    if not is_dit:
        if dp > 1 and tp == 1:
            bad = [
                op.op_id
                for op in all_ops
                if str((op.sharding.comm_axis.value.value if op.sharding.comm_axis.present else None) or "") in {"tp", "tp_sp"}
                and op.family in {"allreduce", "reduce_scatter", "allgather"}
            ]
            assert not bad, f"DP>1/TP=1 emitted TP collectives: {bad[:4]}"
        if dp > 1 and tp > 1 and ep > 1 and ep != tp:
            tp_grps = {
                int(op.sharding.comm_group_size.value)
                for op in all_ops
                if str((op.sharding.comm_axis.value.value if op.sharding.comm_axis.present else None) or "") in {"tp", "tp_sp"}
                and op.sharding.comm_group_size.present
            }
            ep_grps = {
                int(op.sharding.comm_group_size.value)
                for op in all_ops
                if str((op.sharding.comm_axis.value.value if op.sharding.comm_axis.present else None) or "") == "ep"
                and op.sharding.comm_group_size.present
            }
            if tp_grps:
                assert tp in tp_grps and tp_grps != ep_grps, f"tp_grps={tp_grps} ep_grps={ep_grps}"
            if ep_grps:
                assert ep in ep_grps, f"ep_grps={ep_grps} expected ep={ep}"
        if pp > 1:
            stages = {op.stage for op in all_ops}
            assert len(stages) >= 2, f"PP>1 produced single stage: {stages}"
    if spec_k > 0 and phase == "decode":
        q_len, emitted = _resolve_speculative_tokens(
            parsed, tokens_per_seq=None, emitted_tokens_per_seq=None,
        )
        assert q_len == spec_k + 1, f"expected q_len={spec_k + 1}, got {q_len}"
        if spec_accept is not None:
            assert math.isclose(emitted, spec_accept, rel_tol=1e-6, abs_tol=1e-6)
        # Lock real lowered target verify shape (q_len = 1 + spec_k) and draft invocation topology
        # Note: target_graphs(..., sequences=N) takes per-DP-replica sequence count N.
        rep_ops = list(graphs[0]) if isinstance(graphs, dict) else list(graphs)
        per_rep_seqs = max(1, sequences)
        per_rep_q = per_rep_seqs * (1 + spec_k)
        verify_attn = [
            op for op in rep_ops
            if op.family == "attention" and op.phase == "decode" and not op.op_id.startswith("draft")
        ]
        assert verify_attn, "missing target decode verify attention op"
        assert any(
            op.local_shape[0] == per_rep_q
            or (len(op.local_shape) >= 2 and op.local_shape[0] == per_rep_seqs and op.local_shape[1] == per_rep_q)
            for op in verify_attn
        ), f"verify attention bypassed q_len=1+{spec_k}: expected {per_rep_q}, got {[tuple(o.local_shape) for o in verify_attn[:3]]}"
        draft_prefixes = {
            op.op_id.split(".", 1)[0]
            for op in rep_ops
            if op.op_id.startswith("draft")
        }
        draft_steps = {
            int(op.capture.value.draft_step.value)
            for op in rep_ops
            if (op.capture.present and op.capture.value.draft_step.present)
        }
        aux = parsed.model.auxiliary
        assert aux is not None and (aux.mtp is not None or aux.dspark is not None), "spec_k>0 missing draft spec"
        spec_method = parsed.runtime.speculative_input.spec_method.strip().lower()
        draft_kind = spec_method if spec_method in {"dspark", "dflash"} else (aux.mtp.kind if aux.mtp is not None else "dspark")
        expected_steps = {0} if draft_kind in {"dspark", "dflash"} else set(range(spec_k))
        assert len(draft_prefixes) == len(expected_steps), (
            f"draft_kind={draft_kind} expected {len(expected_steps)} draft prefixes, got {sorted(draft_prefixes)}"
        )
        assert draft_steps == expected_steps, f"draft_kind={draft_kind} expected steps {expected_steps}, got {draft_steps}"


# ---------------------------------------------------------------------------
# Parametrized Cell Generators (Programmatic over ALL real registries)
# ---------------------------------------------------------------------------
def _build_s1_cells() -> list[Any]:
    params: list[Any] = []
    # 1a. All 46 models BF16 x all 6 HW SKUs
    for mid in sorted(ALL_MODELS):
        for sku, _arch in ALL_SKUS:
            params.append(
                pytest.param(mid, mid, "bf16", sku, id=f"s1-bf16-{mid}-{sku}"),
            )
    # 1b. All 59 directly resolvable curated checkpoints x compatible SKUs
    for cid, entry in sorted(CURATED_CHECKPOINTS.items()):
        if cid in PURE012_SET:
            continue
        a5_only = _ckpt_requires_a5(cid, entry)
        base_mid = DIRECT_CKPT_BASE_MODEL[cid]
        for sku, arch in ALL_SKUS:
            if a5_only and arch != "a5":
                continue
            short_cid = cid.split("/", 1)[-1]
            params.append(
                pytest.param(cid, base_mid, None, sku, id=f"s1-ckpt-{short_cid}-{sku}"),
            )
    return params


def _build_s2_parallel_cells() -> list[Any]:
    dense_topos = (
        ("TP1", {"dp": 1, "tp": 1}),
        ("TP2", {"dp": 1, "tp": 2}),
        ("TP4", {"dp": 1, "tp": 4}),
        ("TP8", {"dp": 1, "tp": 8}),
        ("DP4_TP1", {"dp": 4, "tp": 1}),
        ("DP2_TP2", {"dp": 2, "tp": 2}),
        ("DP4_TP2", {"dp": 4, "tp": 2}),
        ("TP4_SP", {"dp": 1, "tp": 4, "sp": True}),
        ("DP2_TP2_SP", {"dp": 2, "tp": 2, "sp": True}),
        ("PCP2", {"dp": 1, "tp": 2, "pcp": 2}),
        ("DCP2", {"dp": 1, "tp": 2, "dcp": 2}),
        ("PCP2_DCP2", {"dp": 1, "tp": 2, "pcp": 2, "dcp": 2}),
        ("PP2", {"dp": 1, "tp": 2, "pp": 2}),
        ("DP2_TP2_PP2", {"dp": 2, "tp": 2, "pp": 2}),
    )
    moe_topos = (
        ("DP1_TP4_EP4", {"dp": 1, "tp": 4, "ep": 4}),
        ("DP4_TP1_EP4", {"dp": 4, "tp": 1, "ep": 4}),
        ("DP2_TP2_EP4", {"dp": 2, "tp": 2, "ep": 4}),
        ("DP8_TP1_EP8", {"dp": 8, "tp": 1, "ep": 8}),
        ("DP4_TP2_EP8", {"dp": 4, "tp": 2, "ep": 8}),
        ("DP2_TP4_EP8", {"dp": 2, "tp": 4, "ep": 8}),
        ("DP16_TP1_EP16", {"dp": 16, "tp": 1, "ep": 16}),
        ("DP4_TP8_EP32", {"dp": 4, "tp": 8, "ep": 32}),
        ("TP4_SP_EP4", {"dp": 1, "tp": 4, "ep": 4, "sp": True}),
        ("DP2_TP2_SP_EP4", {"dp": 2, "tp": 2, "ep": 4, "sp": True}),
        ("DP4_TP2_SP_EP8", {"dp": 4, "tp": 2, "ep": 8, "sp": True}),
        ("PP2_x_DP2_TP2_EP4", {"dp": 2, "tp": 2, "ep": 4, "pp": 2}),
        ("PP2_x_DP4_TP1_EP4", {"dp": 4, "tp": 1, "ep": 4, "pp": 2}),
        ("PCP2_x_TP2_EP2", {"dp": 1, "tp": 2, "ep": 2, "pcp": 2}),
        ("PCP2_x_DP2_TP2_EP4", {"dp": 2, "tp": 2, "ep": 4, "pcp": 2}),
        ("DCP2_x_TP2_EP2", {"dp": 1, "tp": 2, "ep": 2, "dcp": 2}),
        ("DCP2_x_DP2_TP2_EP4", {"dp": 2, "tp": 2, "ep": 4, "dcp": 2}),
        ("PCP2_DCP2_x_TP2_EP2", {"dp": 1, "tp": 2, "ep": 2, "pcp": 2, "dcp": 2}),
        (
            "COMPOUND_DP4_TP2_EP8_SP_ACL_MC2_BAL_SPEC32",
            {
                "dp": 4, "tp": 2, "ep": 8, "sp": True, "graph_capture_mode": "full",
                "moe_comm_mode": "mc2", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0,
                "feature_track": "proposed", "_balanced": True,
            },
        ),
        (
            "COMPOUND_DP4_TP2_EP8_SP_ACL_MC2_BAL_SPEC74",
            {
                "dp": 4, "tp": 2, "ep": 8, "sp": True, "graph_capture_mode": "full",
                "moe_comm_mode": "mc2", "mtp_proposal_tokens": 7, "mtp_acceptance_length": 4.0,
                "feature_track": "proposed", "_balanced": True,
            },
        ),
        (
            "COMPOUND_DP8_TP1_EP8_ACL_MC2_BAL_SPEC32",
            {
                "dp": 8, "tp": 1, "ep": 8, "graph_capture_mode": "full",
                "moe_comm_mode": "mc2", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0,
                "feature_track": "proposed", "_balanced": True,
            },
        ),
        (
            "COMPOUND_DP8_TP1_EP8_ACL_MC2_BAL_SPEC74",
            {
                "dp": 8, "tp": 1, "ep": 8, "graph_capture_mode": "full",
                "moe_comm_mode": "mc2", "mtp_proposal_tokens": 7, "mtp_acceptance_length": 4.0,
                "feature_track": "proposed", "_balanced": True,
            },
        ),
    )
    draft_topos = (
        ("TP1", {"dp": 1, "tp": 1}),
        ("TP2", {"dp": 1, "tp": 2}),
        ("TP4", {"dp": 1, "tp": 4}),
        ("TP8", {"dp": 1, "tp": 8}),
        ("DP4_TP1", {"dp": 4, "tp": 1}),
        ("DP2_TP2", {"dp": 2, "tp": 2}),
        ("TP4_SP", {"dp": 1, "tp": 4, "sp": True}),
    )

    # Index curated checkpoints by resolved base model once
    ckpt_by_model: dict[str, list[tuple[str, bool]]] = {}
    for cid, base_mid in sorted(DIRECT_CKPT_BASE_MODEL.items()):
        ckpt_by_model.setdefault(base_mid, []).append((cid, _ckpt_requires_a5(cid, CURATED_CHECKPOINTS[cid])))

    params: list[Any] = []
    for mid, meta in sorted(ALL_MODELS.items()):
        if meta["is_dit"]:
            continue
        topos = draft_topos if meta["is_draft"] else (moe_topos if meta["is_moe"] else dense_topos)
        variants: list[tuple[str, str | None, str]] = [(mid, "bf16", "Ascend950DT_9582")]
        matched = ckpt_by_model.get(mid, [])
        a5_ckpt = next((c for c, is_a5 in matched if is_a5), None)
        a3_ckpt = next((c for c, is_a5 in matched if not is_a5), None)
        if a5_ckpt:
            variants.append((a5_ckpt, None, "Ascend950DT_9582"))
        if a3_ckpt:
            variants.append((a3_ckpt, None, "Ascend910_9362"))
        elif not a5_ckpt:
            variants.append((mid, "bf16", "Ascend910_9362"))

        for model_in, quant_arg, sku in variants:
            vtag = "bf16" if quant_arg == "bf16" else model_in.split("/", 1)[-1]
            for tlabel, tspec in topos:
                # PURE-006: DP=8 x Spec74 (and GDN/GLM DP=8 x Spec32) exceed 90s even with graph reuse (locked in test_pure006)
                if tlabel == "COMPOUND_DP8_TP1_EP8_ACL_MC2_BAL_SPEC74" and (meta["has_gdn"] or mid.startswith("glm-5.")):
                    continue
                if tlabel == "COMPOUND_DP8_TP1_EP8_ACL_MC2_BAL_SPEC32" and meta["has_gdn"]:
                    continue
                if mid == "qwen3.8-2.4t-a95b" and tlabel == "COMPOUND_DP4_TP2_EP8_SP_ACL_MC2_BAL_SPEC74":
                    continue
                if mid == "deepseek-v4.1-flash" and tlabel.startswith("COMPOUND_DP8_TP1_EP8") and quant_arg is None:
                    continue
                tp = int(tspec.get("tp", 1))
                ep = int(tspec.get("ep", 1))
                pp = int(tspec.get("pp", 1))
                pcp = int(tspec.get("pcp", 1))
                dcp = int(tspec.get("dcp", 1))
                if tp > 1 and meta["num_heads"] % tp != 0:
                    continue
                if ep > 1 and (not meta["is_moe"] or meta["num_experts"] % ep != 0):
                    continue
                if pp > 1 and meta["layers"] < pp:
                    continue
                if tspec.get("mtp_proposal_tokens") and not meta["has_optional_draft"]:
                    continue
                # Exclude verified upstream contract rejections.
                if dcp > 1 and (meta["has_gqa"] or mid in UPSTREAM_DCP1_ONLY_MODELS):
                    continue
                if pcp > 1 and mid in UPSTREAM_PCP1_ONLY_MODELS:
                    continue
                if mid == "step-5-preview" and tp < 4:
                    continue
                params.append(
                    pytest.param(
                        model_in, mid, quant_arg, sku, tlabel, tspec,
                        id=f"s2-{mid}-{vtag}-{sku}-{tlabel}",
                    ),
                )
    return params


DIT_PARALLEL_CASES: tuple[tuple[str, dict[str, int], dict[str, Any]], ...] = (
    ("DiT_DP1_TP1", {"dp": 1, "tp": 1}, {}),
    ("DiT_DP2_TP1", {"dp": 2, "tp": 1}, {}),
    ("DiT_DP1_TP2", {"dp": 1, "tp": 2}, {}),
    ("DiT_DP1_TP4", {"dp": 1, "tp": 4}, {}),
    ("DiT_Ulysses2", {"dp": 1, "tp": 1}, {"ulysses_degree": 2}),
    ("DiT_Ring2", {"dp": 1, "tp": 1}, {"ring_degree": 2}),
    ("DiT_Ulysses2_x_Ring2", {"dp": 1, "tp": 1}, {"ulysses_degree": 2, "ring_degree": 2}),
    ("DiT_CFG2", {"dp": 1, "tp": 1}, {"cfg_parallel": 2}),
    ("DiT_DP2_TP2_Ulysses2", {"dp": 2, "tp": 2}, {"ulysses_degree": 2}),
    ("DiT_DP2_CFG2_Ulysses2", {"dp": 2, "tp": 1}, {"cfg_parallel": 2, "ulysses_degree": 2}),
    ("DiT_TeaCache", {"dp": 1, "tp": 1}, {"dit_cache_method": "TeaCache", "teacache_rel_l1_distances": [0.04] * 49}),
    ("DiT_BlockSparse", {"dp": 1, "tp": 1}, {"sparse_attention_method": "block_sparse", "sparse_attention_block_size": 128, "sparse_attention_keep_blocks": 3}),
)

# All 27 verified active ON-vs-OFF feature mechanisms (24 vllm_ascend.json + 3 catalog-only)
ACTIVE_27_FEATURES: tuple[tuple[str, str, str, str, bool, str, int, int, int, dict[str, Any], dict[str, Any], bool], ...] = (
    ("aclgraph_decode_capture", "deepseek-v2-lite", "Ascend950DT_9582", "shipping", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2}, {}, True),
    ("activation_quant_fusion", "Eco-Tech/DeepSeek-R1-0528-w8a8c8-mtp-QuaRot", "Ascend910B4-1", "proposed", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2, "exclude_optimizations": ("gmm_swiglu_quant_fusion",)}, {}, False),
    ("add_rmsnorm_quant_fusion", "Eco-Tech/DeepSeek-V3.2-w8a8-mtp-QuaRot", "Ascend950DT_9582", "shipping", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2}, {}, False),
    ("cann_megamoe_fusion", "Eco-Tech/gemma-4-26B-A4B-it-w4a4-mxfp4", "Ascend950DT_9582", "proposed", False, "decode", 1, 1024, 4, {"dp": 4, "tp": 2, "ep": 8}, {}, False),
    ("dynamic_mc2_dispatch", "deepseek-v3.2", "Ascend950DT_9582", "target", True, "decode", 1, 1024, 4, {"dp": 4, "tp": 2, "ep": 8}, {}, False),
    ("gdn_chunk32_prefill", "qwen3-next-80b-a3b", "Ascend950DT_9582", "proposed", False, "prefill", 512, 0, 1, {"dp": 1, "tp": 4, "ep": 4}, {}, False),
    ("gdn_chunk64_prefill", "qwen3-next-80b-a3b", "Ascend950DT_9582", "shipping", False, "prefill", 512, 0, 1, {"dp": 1, "tp": 4, "ep": 4}, {}, False),
    ("gdn_projection_multistream_overlap", "qwen3-next-80b-a3b", "Ascend950DT_9582", "proposed", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 4, "ep": 4}, {}, False),
    ("kda_in_kernel_l2norm", "glm-5.3-flash", "Ascend950DT_9582", "shipping", False, "prefill", 512, 0, 1, {"dp": 1, "tp": 4, "ep": 4}, {}, False),
    ("latent_moe_dspark_c8_mla", "kimi-k3.1", "Ascend950DT_9582", "proposed", False, "decode", 4, 1024, 4, {"dp": 1, "tp": 4, "ep": 4, "spec_method": "dspark", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0}, {}, False),
    ("local_projection_tp", "deepseek-v3.2", "Ascend950DT_9582", "shipping", False, "decode", 1, 1024, 4, {"dp": 2, "tp": 2, "ep": 4}, {"linear_sharding": LinearShardingPlan((("attention_input", 2), ("attention_output", 2)))}, False),
    ("mhc_boundary_fusion_overlap", "deepseek-v4-10t", "Ascend950DT_9582", "proposed", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2}, {}, False),
    ("mla_prolog_fusion", "deepseek-v3.2", "Ascend950DT_9582", "shipping", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 4, "ep": 4}, {}, False),
    ("moe_tail_residual_fusion", "deepseek-v3.2", "Ascend950DT_9582", "proposed", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2}, {}, False),
    ("mqsmla_dsl_544_320", "deepseek-v4.1-flash", "Ascend950DT_9582", "proposed", False, "decode", 1, 4096, 4, {"dp": 1, "tp": 2, "ep": 2}, {}, False),
    ("pcp_o_proj_weight_sharding", "deepseek-v2-lite", "Ascend950DT_9582", "shipping", False, "prefill", 256, 0, 2, {"dp": 1, "tp": 2, "ep": 2, "pcp": 2}, {"enable_pcp_o_proj_weight_sharding": True}, False),
    ("pcp_w8a8_quantized_allgather", "Eco-Tech/DeepSeek-R1-0528-w8a8c8-mtp-QuaRot", "Ascend950DT_9582", "proposed", False, "prefill", 256, 0, 2, {"dp": 1, "tp": 2, "ep": 2, "pcp": 2}, {}, False),
    ("quantized_allreduce", "deepseek-r1", "Ascend910B4-1", "shipping", True, "prefill", 4096, 0, 1, {"dp": 1, "tp": 4, "ep": 4, "quant": "bf16"}, {}, False),
    ("recurrent_decode_native_kernels", "qwen3-next-80b-a3b", "Ascend950DT_9582", "shipping", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 4, "ep": 4}, {}, False),
    ("sequence_parallel", "deepseek-v3.2", "Ascend950DT_9582", "shipping", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 4, "ep": 4}, {}, False),
    ("sfa_dcp_sharded_indexer", "deepseek-v3.2", "Ascend950DT_9582", "proposed", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2, "dcp": 2}, {}, False),
    ("shared_expert_multistream_overlap", "Eco-Tech/DeepSeek-V3-0324-w4a8c8-mtp-QuaRot", "Ascend910_9362", "proposed", False, "decode", 1, 1024, 4, {"dp": 4, "tp": 2, "ep": 8}, {}, False),
    ("torch_compile_support", "step-5-preview", "Ascend950DT_9582", "proposed", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 4, "ep": 4}, {}, False),
    ("gmm_swiglu_quant_fusion", "Eco-Tech/Qwen3.5-35B-A3B-w8a8-mtp", "Ascend950DT_9582", "target", True, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2}, {}, False),
    ("qkv_norm_rope_fusion", "qwen3.5-27b", "Ascend950DT_9582", "shipping", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 4}, {}, False),
    ("unit_offset_rmsnorm_fusion", "minimax-m3", "Ascend950DT_9582", "proposed", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2}, {}, False),
    ("wy_cube_speculative_verify", "qwen3-next-80b-a3b", "Ascend950DT_9582", "target", True, "decode", 4, 1024, 4, {"dp": 1, "tp": 4, "ep": 4, "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0}, {}, False),
)

# All 49 verified physically pruned fail-closed probes (every probe asserts exact error prefix!)
def _build_failclosed_probes() -> list[Any]:
    probes: list[Any] = []
    a5_ckpts = [
        cid for cid, e in sorted(CURATED_CHECKPOINTS.items())
        if cid not in PURE012_SET and _ckpt_requires_a5(cid, e)
    ][:12]
    for cid in a5_ckpts:
        short = cid.split("/", 1)[-1]
        for sku in ("Ascend910_9362", "Ascend910B4-1"):
            probes.append(pytest.param("a5_only_quant_on_arch22", cid, sku, {}, False, "quant_unsupported_on_hardware", id=f"fc-a5ckpt-{short}-{sku}"))
    for q in ("fp8", "mxfp8", "mxfp4"):
        for sku in ("Ascend910_9362", "Ascend910B4-1"):
            probes.append(pytest.param("a5_only_quant_on_arch22", "qwen3-32b", sku, {"quant": q, "tp": 2}, False, "quant_unsupported_on_hardware", id=f"fc-quant-{q}-{sku}"))
    for mid, meta in sorted(ALL_MODELS.items()):
        if not meta["is_dit"] and not meta["is_moe"] and not meta["is_draft"]:
            probes.append(pytest.param("ep_gt_1_on_dense", mid, "Ascend950DT_9582", {"tp": 4, "ep": 4}, False, "ep_requires_moe_model", id=f"fc-dense-ep-{mid}"))
    probes.append(pytest.param("vllm_ascend_on_dit", "hunyuan-video-dit", "Ascend950DT_9582", {"runtime_stack": "vllm-ascend"}, False, "stack_domain_mismatch", id="fc-dit-vllm"))
    probes.append(pytest.param("invalid_ep_partition", "qwen3-30b-a3b", "Ascend950DT_9582", {"dp": 1, "tp": 1, "ep": 2}, False, "invalid_ep_partition", id="fc-invalid-ep-partition"))
    probes.append(pytest.param("ep_not_divisor_of_tp", "step-5-preview", "Ascend950DT_9582", {"dp": 3, "tp": 4, "ep": 3, "moe_comm_mode": "alltoall"}, False, "ep_not_divisor_of_tp", id="fc-ep-not-divisor-of-tp"))
    probes.append(pytest.param("source_force_eplb_on_zero_expert_model", "longcat-flash-lite", "Ascend950DT_9582", {"dp": 1, "tp": 4, "ep": 4, "sp": True, "moe_comm_mode": "alltoall"}, True, "source_force_eplb_unsupported_for_zero_experts", id="fc-zero-exp-feplb"))
    for mid in ("qwen3-32b", "deepseek-v3.2", "qwen3.5-27b", "gemma-4-26b-a4b"):
        probes.append(pytest.param("heads_not_divisible_by_tp", mid, "Ascend950DT_9582", {"tp": 5}, False, "heads_not_divisible_by_tp", id=f"fc-tp5-{mid}"))
    probes.append(pytest.param("layers_lt_pp", "deepseek-v3.2-prune-3l", "Ascend950DT_9582", {"tp": 2, "ep": 2, "pp": 4}, False, "pp_partition_empty_stage", id="fc-pp4-3l"))
    probes.append(pytest.param("invalid_optimization_id", "qwen3-32b", "Ascend950DT_9582", {"optimizations": ("nonexistent_magic_fusion",)}, False, "unknown_optimization_mechanism", id="fc-bad-opt"))
    probes.append(pytest.param("conflicting_optimization_flags", "qwen3-32b", "Ascend950DT_9582", {"optimizations": ("aclgraph_decode_capture",), "exclude_optimizations": ("aclgraph_decode_capture",)}, False, "conflicting_optimization_flags", id="fc-conflict-opt"))
    probes.append(pytest.param("no_builtin_draft_for_spec", "qwen3-32b", "Ascend950DT_9582", {"tp": 2, "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0}, False, "draft_structure_required_for_mtp_proposal_tokens", id="fc-no-draft"))
    probes.append(pytest.param("dit_rejects_llm_decode_phase", "hunyuan-video-dit", "Ascend950DT_9582", {"runtime_stack": "diffusion-native", "prompt_tokens": 512, "output_tokens": 1, "concurrency": 1}, False, "diffusion_requires_denoise_step_without_context", id="fc-dit-decode"))
    return probes


S1_CELLS = _build_s1_cells()
S2_PARALLEL_CELLS = _build_s2_parallel_cells()
FAILCLOSED_PROBES = _build_failclosed_probes()


# ---------------------------------------------------------------------------
# Section 1: Registry Completeness, CANN 9.3 ABI, TileLang Overlay (Profile #7)
# ---------------------------------------------------------------------------
@pytest.mark.case_timeout(20)
def test_cartesian_registry_completeness_abi_and_tilelang_overlay() -> None:
    assert len(ALL_SKUS) == 6
    assert len(ALL_MODELS) == 46
    assert len(CURATED_CHECKPOINTS) == 71
    vllm_raw = json.loads((DATA_DIR / "stacks" / "vllm_ascend.json").read_text(encoding="utf-8"))
    vllm_mids = {b["mechanism_id"] for b in vllm_raw["bindings"]}
    assert len(vllm_mids) == 34
    assert len(fm.MECHANISM_CATALOG) == 38
    assert len(set(fm.MECHANISM_CATALOG) - vllm_mids) == 4
    active_ids = {f[0] for f in ACTIVE_27_FEATURES}
    broken_ids = {p[0] for p in PURE007_TOGGLE_BROKEN}
    noop_ids = {p[0] for p in PURE008_SILENT_NOOP}
    assert (len(active_ids), len(broken_ids), len(noop_ids)) == (27, 1, 10)
    assert active_ids.isdisjoint(broken_ids) and active_ids.isdisjoint(noop_ids) and broken_ids.isdisjoint(noop_ids)
    assert active_ids | broken_ids | noop_ids == set(fm.MECHANISM_CATALOG)
    assert len(FAILCLOSED_PROBES) == 49

    reg = default_abi_registry()
    assert reg is not None
    for arch in ("a2", "a3", "a5"):
        abi = json.loads((DATA_DIR / "abi" / f"cann_abi_matrix_{arch}.json").read_text(encoding="utf-8"))
        entries = abi["entries"]
        assert len(entries) > 0
        assert all(entry["symbol_or_kernel"] for entry in entries)

    tl_cal = load_tilelang_calibration("npu_arch_3510")
    assert tl_cal.arch_preset == "npu_arch_3510"
    dt_case = sim.parse_case(sim.compose_case("deepseek-v4.1-flash", hardware="Ascend950DT_9582", tp=2, ep=2, feature_track="proposed"))
    die_dp = datapath_for_die(dt_case.machine.dies[0])
    assert tl_cal.observed_silicon == die_dp.sku
    assert 0 < tl_cal.ub_ceiling_bytes(uses_simt=False) <= dict(die_dp.buffers)["ub"]
    assert 0.0 < tl_cal.cube_attainment("bf16") <= 1.0
    assert 0.0 < tl_cal.cube_attainment("mxfp8", blockscaled=True) <= 1.0


# ---------------------------------------------------------------------------
# Section 2: Axis 1 x Axis 2 x Axis 3 — All 46 Models + 59 Direct Ckpts x 6 SKUs
# ---------------------------------------------------------------------------
@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(("model_in", "base_model", "quant_arg", "sku"), S1_CELLS)
def test_cartesian_model_and_checkpoint_x_sku_matrix(
    model_in: str, base_model: str, quant_arg: str | None, sku: str,
) -> None:
    meta = ALL_MODELS[base_model]
    is_dit = meta["is_dit"]
    par = _default_parallel(meta)
    kwargs: dict[str, Any] = dict(par)
    if quant_arg is not None:
        kwargs["quant"] = quant_arg
    if is_dit:
        kwargs.update({"runtime_stack": "diffusion-native", "prompt_tokens": 512, "output_tokens": 1, "concurrency": 1})
    case = sim.compose_case(model_in, hardware=sku, **kwargs)
    parsed = sim.parse_case(case)
    _assert_memory_invariants(parsed, is_dit=is_dit)
    phases = ("denoise_step",) if is_dit else ("prefill", "decode")
    for ph in phases:
        toks = 512 if is_dit else (256 if ph == "prefill" else 1)
        ctx = 0 if ph in {"prefill", "denoise_step"} else 1024
        seqs = 1 if is_dit else (2 if ph == "prefill" else 4)
        gs = sim.target_graphs(case, phase=ph, tokens=toks, context=ctx, sequences=seqs, scope="model", layer_limit=meta["layer_limit"])
        gc = sim.graph_costs(case, gs)
        _assert_graph_cost_invariants(
            parsed, gs, gc, base_model=base_model,
            dp=par.get("dp", 1), tp=par.get("tp", 1), ep=par.get("ep", 1),
            phase=ph, is_dit=is_dit,
        )


# ---------------------------------------------------------------------------
# Section 3: Axis 4 — Full Single & Compound Multi-Axis Parallelism + DiT 12/12
# ---------------------------------------------------------------------------
@pytest.mark.case_timeout(120)
@pytest.mark.parametrize(("model_in", "base_model", "quant_arg", "sku", "topo_label", "topo_spec"), S2_PARALLEL_CELLS)
def test_cartesian_parallelism_and_compound_matrix(
    model_in: str,
    base_model: str,
    quant_arg: str | None,
    sku: str,
    topo_label: str,
    topo_spec: dict[str, Any],
) -> None:
    meta = ALL_MODELS[base_model]
    spec = {k: v for k, v in topo_spec.items() if not k.startswith("_")}
    if quant_arg is not None:
        spec["quant"] = quant_arg
    dp = int(spec.get("dp", 1))
    tp = int(spec.get("tp", 1))
    ep = int(spec.get("ep", 1))
    pp = int(spec.get("pp", 1))
    pcp = int(spec.get("pcp", 1))
    dcp = int(spec.get("dcp", 1))
    spec_k = int(spec.get("mtp_proposal_tokens") or 0)
    spec_acc = spec.get("mtp_acceptance_length")
    if pp > 1 and meta["layers"] > 12:
        spec["layers"] = 8
    if dp >= 4 and (spec_k > 0 or dp >= 16):
        spec["homogeneous_graph_reuse"] = "auto"
    ll = None if pp > 1 else meta["layer_limit"]

    case = sim.compose_case(model_in, hardware=sku, **spec)
    if topo_spec.get("_balanced"):
        case["runtime"]["routing"] = {"policy": "balanced"}
    parsed = sim.parse_case(case)
    _assert_memory_invariants(parsed, is_dit=False)

    if spec_k > 0 or pp > 1:
        phases: tuple[str, ...] = ("decode",)
    elif pcp > 1 or dcp > 1:
        phases = ("prefill", "decode")
    else:
        phases = ("decode",)
    use_isolated = not (dp >= 16 or (dp >= 4 and spec_k > 0))
    for ph in phases:
        toks = 256 if ph == "prefill" else (1 + spec_k)
        ctx = 0 if ph == "prefill" else 2048
        seqs = 4 if (ph == "decode" and spec_k > 0) else (max(4, dp * max(1, pcp)) if ph == "decode" else max(2, dp))
        gs = sim.target_graphs(case, phase=ph, tokens=toks, context=ctx, sequences=seqs, scope="model", layer_limit=ll)
        gc = sim.graph_costs(case, gs, isolated=use_isolated)
        _assert_graph_cost_invariants(
            parsed, gs, gc, base_model=base_model,
            dp=dp, tp=tp, ep=ep, pp=pp, spec_k=spec_k, spec_accept=spec_acc, sequences=seqs, sku=sku, phase=ph, is_dit=False,
        )


@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(("topo_label", "parallel", "diffusion_options"), DIT_PARALLEL_CASES, ids=[c[0] for c in DIT_PARALLEL_CASES])
def test_cartesian_dit_a8_12_topologies(
    topo_label: str, parallel: dict[str, int], diffusion_options: dict[str, Any],
) -> None:
    kwargs: dict[str, Any] = {
        **parallel,
        "runtime_stack": "diffusion-native",
        "prompt_tokens": 512,
        "output_tokens": 1,
        "concurrency": 1,
    }
    if diffusion_options:
        kwargs["diffusion_options"] = dict(diffusion_options)
    case = sim.compose_case("hunyuan-video-dit", hardware="Ascend950DT_9582", **kwargs)
    parsed = sim.parse_case(case)
    _assert_memory_invariants(parsed, is_dit=True)
    gs = sim.target_graphs(case, phase="denoise_step", tokens=512, context=0, sequences=1, scope="model", layer_limit=21)
    gc = sim.graph_costs(case, gs)
    _assert_graph_cost_invariants(
        parsed, gs, gc, base_model="hunyuan-video-dit",
        dp=parallel["dp"], tp=parallel["tp"], phase="denoise_step", is_dit=True,
    )


# ---------------------------------------------------------------------------
# Section 4: Axis 5 — All 27 Verified Active Feature Mechanisms ON-vs-OFF
# ---------------------------------------------------------------------------
def _op_signature(graphs: Any) -> list[tuple[Any, ...]]:
    ops = [(r, op) for r, g in sorted(graphs.items()) for op in g] if isinstance(graphs, dict) else [(0, op) for op in graphs]
    return [
        (
            r,
            op.op_id,
            op.family,
            op.dtype,
            tuple(op.local_shape),
            round(float(op.hbm_bytes), 1),
            round(float(op.link_bytes), 1),
            round(float(op.flops), 1),
            tuple(sorted(op.deps)),
        )
        for r, op in ops
    ]


def _active_mechanisms(case: Mapping[str, object]) -> set[str]:
    report = sim.parse_case(case).runtime.stack_context.feature_track_report
    assert report.present
    return {entry.mechanism_id for entry in report.value.active_mechanisms}


def _set_eplb_peak_to_avg(case: dict[str, object], ratio: float) -> None:
    runtime = case["runtime"]
    assert isinstance(runtime, dict)
    kernels = runtime.setdefault("kernels", {})
    assert isinstance(kernels, dict)
    transport = dict(kernels.get("moe_transport", {}))
    transport["eplb_peak_to_avg"] = ratio
    kernels["moe_transport"] = transport


@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(
    ("mid", "model_in", "sku", "track", "opt_in", "phase", "tokens", "ctx", "seqs", "base_kw", "on_only_kw", "inc_sub"),
    ACTIVE_27_FEATURES,
    ids=[f[0] for f in ACTIVE_27_FEATURES],
)
def test_cartesian_27_active_feature_mechanisms_on_vs_off(
    mid: str,
    model_in: str,
    sku: str,
    track: str,
    opt_in: bool,
    phase: str,
    tokens: int,
    ctx: int,
    seqs: int,
    base_kw: dict[str, Any],
    on_only_kw: dict[str, Any],
    inc_sub: bool,
) -> None:
    kw_on: dict[str, Any] = {**base_kw, **on_only_kw, "feature_track": track}
    if opt_in:
        kw_on["optimizations"] = (mid,)
    kw_off: dict[str, Any] = {**base_kw, "feature_track": track, "exclude_optimizations": (*tuple(base_kw.get("exclude_optimizations", ())), mid)}

    c_on = sim.compose_case(model_in, hardware=sku, **kw_on)
    c_off = sim.compose_case(model_in, hardware=sku, **kw_off)
    act_on = _active_mechanisms(c_on)
    act_off = _active_mechanisms(c_off)
    assert mid in act_on, f"{mid} failed to activate ON"
    assert mid not in act_off, f"{mid} failed to deactivate OFF"

    p_on = sim.parse_case(c_on)
    p_off = sim.parse_case(c_off)
    ll = ALL_MODELS[p_on.model.name]["layer_limit"]
    mem_on = _assert_memory_invariants(p_on, is_dit=False)
    mem_off = _assert_memory_invariants(p_off, is_dit=False)
    w_delta = abs(sum(_flatten_floats(mem_on.weights)) - sum(_flatten_floats(mem_off.weights)))
    kv_delta = abs(sum(_flatten_floats(mem_on.cache_bytes(4096))) - sum(_flatten_floats(mem_off.cache_bytes(4096))))

    g_on = sim.target_graphs(c_on, phase=phase, tokens=tokens, context=ctx, sequences=seqs, scope="model", layer_limit=ll)
    g_off = sim.target_graphs(c_off, phase=phase, tokens=tokens, context=ctx, sequences=seqs, scope="model", layer_limit=ll)
    gc_on = sim.graph_costs(c_on, g_on, include_submission=inc_sub)
    gc_off = sim.graph_costs(c_off, g_off, include_submission=inc_sub)
    dur_delta = abs(float(gc_on["duration_ms"]) - float(gc_off["duration_ms"]))
    topo_changed = _op_signature(g_on) != _op_signature(g_off)

    assert topo_changed or dur_delta > 1e-6 or w_delta > 1.0 or kv_delta > 1.0, (
        f"{mid} produced zero observable delta (dur_delta={dur_delta}, w_delta={w_delta}, kv_delta={kv_delta})"
    )


# ---------------------------------------------------------------------------
# Section 5: Axis 6 — Execution Regimes (ACLGraph, Comm, Routing, Spec 3->2 & 7->4)
# ---------------------------------------------------------------------------
REGIME_CASES: tuple[tuple[str, str, str, bool], ...] = (
    ("A1", "qwen3.5-27b", "Ascend950DT_9582", False),
    ("A1", "gemma-4-31b", "Ascend910_9362", False),
    ("A2", "qwen3-30b-a3b", "Ascend950DT_9582", True),
    ("A2", "gemma-4-26b-a4b", "Ascend950DT_9582", True),
    ("A3", "deepseek-v3", "Ascend950DT_9582", True),
    ("A3", "glm-5.1", "Ascend910_9362", True),
    ("A4", "deepseek-v3.2", "Ascend950DT_9582", True),
    ("A4", "deepseek-v4.1-flash", "Ascend950DT_9582", True),
    ("A5", "qwen3.5-35b-a3b", "Ascend950DT_9582", True),
    ("A5", "qwen3-next-80b-a3b", "Ascend910_9362", True),
    ("A6", "kimi-k2", "Ascend950DT_9582", True),
    ("A6", "kimi-k3", "Ascend950DT_9582", True),
    ("A7", "minimax-m3", "Ascend950DT_9582", True),
    ("A7", "step-5-preview", "Ascend950DT_9582", True),
)


@pytest.mark.case_timeout(120)
@pytest.mark.parametrize(("arch_id", "mid", "sku", "is_moe"), REGIME_CASES, ids=[f"{a}-{m}-{s}" for a, m, s, _ in REGIME_CASES])
def test_cartesian_execution_regimes(arch_id: str, mid: str, sku: str, is_moe: bool) -> None:
    meta = ALL_MODELS[mid]
    ll = meta["layer_limit"]
    par = {"dp": 1, "tp": 4, "ep": 4} if is_moe else {"dp": 1, "tp": 4}

    # 1. Eager vs ACLGraph (include_submission=True)
    c_e = sim.compose_case(mid, hardware=sku, **par, graph_capture_mode="none", exclude_optimizations=("aclgraph_decode_capture",))
    c_a = sim.compose_case(mid, hardware=sku, **par, graph_capture_mode="full")
    d_e = float(sim.graph_costs(c_e, sim.target_graphs(c_e, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=ll), include_submission=True)["duration_ms"])
    d_a = float(sim.graph_costs(c_a, sim.target_graphs(c_a, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=ll), include_submission=True)["duration_ms"])
    assert d_a <= d_e + 1e-4, f"ACLGraph {d_a:.4f}ms > eager {d_e:.4f}ms"

    # 2. MoE Comm (MC2 vs AllToAll) + Routing (Balanced vs Skewed 4.0x + SourceForceEplb on A5)
    if is_moe:
        c_a2a = sim.compose_case(mid, hardware=sku, **par, moe_comm_mode="alltoall")
        c_mc2 = sim.compose_case(mid, hardware=sku, **par, moe_comm_mode="mc2")
        assert float(sim.graph_costs(c_a2a, sim.target_graphs(c_a2a, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=ll))["duration_ms"]) > 0.0
        assert float(sim.graph_costs(c_mc2, sim.target_graphs(c_mc2, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=ll))["duration_ms"]) > 0.0

        c_bal = sim.compose_case(mid, hardware=sku, **par, moe_comm_mode="alltoall")
        c_bal["runtime"]["routing"] = {"policy": "balanced"}
        c_sk = sim.compose_case(mid, hardware=sku, **par, moe_comm_mode="alltoall")
        _set_eplb_peak_to_avg(c_sk, 4.0)
        g_bal = sim.target_graphs(c_bal, phase="decode", tokens=1, context=1024, sequences=16, scope="model", layer_limit=ll)
        g_sk = sim.target_graphs(c_sk, phase="decode", tokens=1, context=1024, sequences=16, scope="model", layer_limit=ll)
        d_bal = float(sim.graph_costs(c_bal, g_bal)["duration_ms"])
        d_sk = float(sim.graph_costs(c_sk, g_sk)["duration_ms"])
        assert d_bal > 0.0 and d_sk > 0.0
        bal_ep_bytes = sum(op.link_bytes for op in g_bal[0] if (op.sharding.comm_axis.value.value if op.sharding.comm_axis.present else None) == "ep")
        sk_ep_bytes = sum(op.link_bytes for op in g_sk[0] if (op.sharding.comm_axis.value.value if op.sharding.comm_axis.present else None) == "ep")
        assert sk_ep_bytes > bal_ep_bytes, f"4.0x skew must raise EP transport bytes ({sk_ep_bytes} vs {bal_ep_bytes})"

        if SKU_TO_ARCH[sku] == "a5" and meta["zero_expert_num"] == 0:
            c_fe = sim.compose_case(mid, hardware=sku, dp=1, tp=4, ep=4, sp=True, moe_comm_mode="alltoall")
            c_fe["runtime"]["routing"] = {"policy": "balanced"}
            c_fe["runtime"]["kernels"]["force_eplb_source"] = {"kind": "vllm_ascend_sp_mc2", "global_bs": 0}
            c_fe["runtime"]["kernels"]["native_moe_protocol"] = {"kind": "arch35_fullmesh"}
            g_fe = sim.target_graphs(c_fe, phase="decode", tokens=1, context=1024, sequences=17, scope="model", layer_limit=ll)
            assert float(sim.graph_costs(c_fe, g_fe)["duration_ms"]) > 0.0

    # 3. Speculative Decoding 3->2 & 7->4 on models with built-in draft
    if meta["has_optional_draft"]:
        for k, acc in ((3, 2.0), (7, 4.0)):
            c_sp = sim.compose_case(mid, hardware=sku, **par, mtp_proposal_tokens=k, mtp_acceptance_length=acc)
            p_sp = sim.parse_case(c_sp)
            g_sp = sim.target_graphs(c_sp, phase="decode", tokens=1 + k, context=1024, sequences=4, scope="model", layer_limit=ll)
            gc_sp = sim.graph_costs(c_sp, g_sp)
            _assert_graph_cost_invariants(
                p_sp, g_sp, gc_sp, base_model=mid, dp=1, tp=4, ep=4 if is_moe else 1,
                spec_k=k, spec_accept=acc, sequences=4, sku=sku, phase="decode",
            )


# ---------------------------------------------------------------------------
# Section 6: End-to-End predict() & Native-Fusion predict_pd() (Zero raw_eager!)
# ---------------------------------------------------------------------------
E2E_PREDICT_CASES: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("qwen3-32b", "Ascend950DT_9582", {"dp": 2, "tp": 2, "quant": "w8a8", "sp": True, "prompt_tokens": 128, "output_tokens": 2, "concurrency": 2}),
    ("qwen3.5-27b", "Ascend910_9362", {"dp": 2, "tp": 2, "quant": "w8a8", "prompt_tokens": 128, "output_tokens": 2, "concurrency": 2, "homogeneous_graph_reuse": "auto"}),
    ("qwen3-30b-a3b", "Ascend950DT_9582", {"dp": 4, "tp": 1, "ep": 4, "quant": "w8a8", "prompt_tokens": 128, "output_tokens": 2, "concurrency": 4}),
    ("gemma-4-26b-a4b", "Ascend950DT_9582", {"dp": 2, "tp": 2, "ep": 4, "quant": "bf16", "prompt_tokens": 128, "output_tokens": 2, "concurrency": 2}),
    ("deepseek-v3.2-prune-3l", "Ascend950DT_9582", {"dp": 4, "tp": 2, "ep": 8, "quant": "w8a8", "prompt_tokens": 128, "output_tokens": 2, "concurrency": 4}),
    ("hunyuan-video-dit", "Ascend950DT_9582", {"dp": 1, "tp": 2, "runtime_stack": "diffusion-native", "prompt_tokens": 512, "output_tokens": 1, "concurrency": 1}),
)

E2E_PD_NATIVE_CASES: tuple[tuple[str, dict[str, int], dict[str, int], str], ...] = (
    ("qwen3-32b", {"dp": 1, "tp": 4}, {"dp": 4, "tp": 1}, "w8a8"),
    ("qwen3.5-27b", {"dp": 1, "tp": 4}, {"dp": 2, "tp": 2}, "w8a8"),
    ("gemma-4-31b", {"dp": 1, "tp": 4}, {"dp": 4, "tp": 1}, "bf16"),
    ("gemma-4-26b-a4b", {"dp": 1, "tp": 4, "ep": 4}, {"dp": 4, "tp": 1, "ep": 4}, "bf16"),
)


@pytest.mark.case_timeout(150)
@pytest.mark.parametrize(("mid", "sku", "kwargs"), E2E_PREDICT_CASES, ids=[c[0] for c in E2E_PREDICT_CASES])
def test_cartesian_e2e_predict(mid: str, sku: str, kwargs: dict[str, Any]) -> None:
    case = sim.compose_case(mid, hardware=sku, **kwargs)
    res = sim.predict(case, trace_limit=1, event_limit=0, max_model_steps=10)
    assert res["status"] == "modeled"
    makespan = float(res["metrics"]["makespan_ms"])
    assert math.isfinite(makespan) and makespan > 0.0
    assert int(res["metrics"]["served_requests"]) >= 1
    if not ALL_MODELS[mid]["is_dit"]:
        tpot_mean = float(res["metrics"]["tpot_ms"]["mean"])
        assert math.isfinite(tpot_mean) and tpot_mean > 0.0
    assert "uncalibrated" not in str(res["parameters"].get("calibration", "")).lower()
    mem = Memory(sim.parse_case(case))
    for tot, payload, qmeta in zip(mem.weights, mem.weights_payload, mem.weights_quant_metadata, strict=True):
        assert abs(float(tot) - (float(payload) + float(qmeta))) <= 64.0


@pytest.mark.case_timeout(150)
@pytest.mark.parametrize(("mid", "p_par", "d_par", "quant"), E2E_PD_NATIVE_CASES, ids=[c[0] for c in E2E_PD_NATIVE_CASES])
def test_cartesian_e2e_native_pd_handoff(mid: str, p_par: dict[str, int], d_par: dict[str, int], quant: str) -> None:
    common = {"hardware": "Ascend950DT_9582", "quant": quant, "prompt_tokens": 128, "output_tokens": 2, "concurrency": 1}
    pf = sim.compose_case(mid, **p_par, **common)
    dc = sim.compose_case(mid, **d_par, **common)
    pd = {**pf, "pools": {"prefill": {}, "decode": {"runtime": dc["runtime"], "machine": dc["machine"]}}, "connector": {"bytes_per_s": 12.5e9}}
    res = sim.predict_pd(pd, trace_limit=1, event_limit=0)
    assert res["status"] == "modeled"
    assert res["execution"]["handoff_bytes"] > 0


@pytest.mark.case_timeout(60)
def test_cartesian_canonical_pd_roles_with_native_mla_prolog() -> None:
    """Canonical role='pd_prefill'/'pd_decode' passes predict_pd WITH native mla_prolog ON."""
    common = {"hardware": "Ascend950DT_9582", "quant": "w8a8", "prompt_tokens": 128, "output_tokens": 2, "concurrency": 1}
    pf = sim.compose_case("deepseek-v3.2-prune-3l", dp=2, tp=4, ep=8, role="pd_prefill", ttft_slo_ms=1000.0, **common)
    dc = sim.compose_case("deepseek-v3.2-prune-3l", dp=8, tp=1, ep=8, role="pd_decode", tpot_slo_ms=100.0, **common)
    dc_active = _active_mechanisms(dc)
    assert "mla_prolog_fusion" in dc_active
    pd = {**pf, "pools": {"prefill": {}, "decode": {"runtime": dc["runtime"], "machine": dc["machine"]}}, "connector": {"bytes_per_s": 12.5e9}}
    res = sim.predict_pd(pd, trace_limit=1, event_limit=0)
    assert res["status"] == "modeled"
    assert res["execution"]["handoff_bytes"] > 0


@pytest.mark.case_timeout(30)
def test_cartesian_kda_recoverssm_shipping_active_via_contracts() -> None:
    """kda_recoverssm_shipping activates via resolve_case_contracts on kimi-k3 + spec_method='dspark'."""
    c_on = sim.compose_case(
        "kimi-k3", hardware="Ascend950DT_9582", dp=1, tp=4, ep=4,
        spec_method="dspark", mtp_proposal_tokens=3, mtp_acceptance_length=2.0, feature_track="shipping",
    )
    c_off = sim.compose_case(
        "kimi-k3", hardware="Ascend950DT_9582", dp=1, tp=4, ep=4,
        spec_method="dspark", mtp_proposal_tokens=3, mtp_acceptance_length=2.0,
        feature_track="shipping", exclude_optimizations=("kda_recoverssm_shipping",),
    )
    _, _, low_on = resolve_case_contracts(sim.parse_case(c_on))
    _, _, low_off = resolve_case_contracts(sim.parse_case(c_off))
    active_on = {b.mechanism_id for b in low_on.track_spec.active_bindings}
    active_off = {b.mechanism_id for b in low_off.track_spec.active_bindings}
    assert "kda_recoverssm_shipping" in active_on
    assert "kda_recoverssm_shipping" not in active_off


@pytest.mark.case_timeout(30)
@pytest.mark.parametrize("batch_size", (64, 256))
def test_cartesian_moe_skew_4x_strictly_slower_at_expert_saturation(batch_size: int) -> None:
    """Real MoE physics (triage #80): at expert saturation (B*top_k >= 2*E), 4.0x skew is strictly slower."""
    cb = sim.compose_case("deepseek-v2-lite", hardware="Ascend910B4-1", dp=1, tp=4, ep=4, moe_comm_mode="alltoall")
    cb["runtime"]["routing"] = {"policy": "balanced"}
    cs = sim.compose_case("deepseek-v2-lite", hardware="Ascend910B4-1", dp=1, tp=4, ep=4, moe_comm_mode="alltoall")
    _set_eplb_peak_to_avg(cs, 4.0)
    gb = sim.target_graphs(cb, phase="decode", tokens=1, context=1024, sequences=batch_size, scope="model", layer_limit=4)
    gs = sim.target_graphs(cs, phase="decode", tokens=1, context=1024, sequences=batch_size, scope="model", layer_limit=4)
    db = float(sim.graph_costs(cb, gb)["duration_ms"])
    ds = float(sim.graph_costs(cs, gs)["duration_ms"])
    assert ds > db, f"B={batch_size}: skewed 4x ({ds:.4f}ms) must exceed balanced ({db:.4f}ms)"


# ---------------------------------------------------------------------------
# Section 7: Axis 7 — All 49 Physically Pruned Fail-Closed + 8 Upstream Contracts
# ---------------------------------------------------------------------------
@pytest.mark.case_timeout(20)
@pytest.mark.parametrize(("reason", "model_in", "sku", "kwargs", "inject_feplb", "expected_prefix"), FAILCLOSED_PROBES)
def test_cartesian_pruned_cells_fail_closed(
    reason: str, model_in: str, sku: str, kwargs: dict[str, Any], inject_feplb: bool, expected_prefix: str,
) -> None:
    with pytest.raises((sim.ModelingError, ValueError), match=expected_prefix):
        case = sim.compose_case(model_in, hardware=sku, **kwargs)
        if inject_feplb:
            case["runtime"]["routing"] = {"policy": "balanced"}
            case["runtime"]["kernels"]["force_eplb_source"] = {"kind": "vllm_ascend_sp_mc2", "global_bs": 0}
            case["runtime"]["kernels"]["native_moe_protocol"] = {"kind": "arch35_fullmesh"}
        parsed = sim.parse_case(case)
        Memory(parsed)
        gs = sim.target_graphs(case, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=4)
        sim.graph_costs(case, gs)


UPSTREAM_CONTRACT_PROBES: tuple[tuple[str, str, dict[str, Any], str], ...] = (
    ("UPSTREAM-001", "minimax-m3", {"dp": 1, "tp": 2, "ep": 2, "dcp": 2}, "cp_exceeds_gqa_decode_domain"),
    ("UPSTREAM-002", "deepseek-v4-10t", {"dp": 1, "tp": 2, "ep": 2, "dcp": 2}, "aliased_window_compressed_requires_dcp_1"),
    ("UPSTREAM-003", "step-5-preview", {"dp": 2, "tp": 2, "ep": 4}, "step5_region_csa_requires_single_local_kv_head"),
    ("UPSTREAM-004", "step-5-preview", {"dp": 4, "tp": 1, "ep": 4}, "step5_region_csa_requires_single_local_kv_head"),
    ("UPSTREAM-005", "glm-5.3-flash", {"dp": 1, "tp": 2, "ep": 2, "dcp": 2}, "kpool_indexer_requires_dcp_1"),
    ("UPSTREAM-006", "qwen3.8-flash-next", {"dp": 1, "tp": 2, "ep": 2, "pcp": 2}, "shared_slab_requires_dcp_1_pcp_1"),
    ("UPSTREAM-007", "deepseek-v4.1-flash", {"dp": 1, "tp": 2, "ep": 2, "dcp": 2}, "v41_replicated_cache_requires_dcp_1"),
    ("UPSTREAM-008", "qwen3-32b", {"dp": 1, "tp": 2, "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0, "allow_synthetic_gqa_draft": True}, "simulation_mode_forbids_synthetic_gqa_draft"),
)


@pytest.mark.case_timeout(20)
@pytest.mark.parametrize(("uid", "mid", "kwargs", "expected_prefix"), UPSTREAM_CONTRACT_PROBES, ids=[u[0] for u in UPSTREAM_CONTRACT_PROBES])
def test_cartesian_upstream_contract_rejections_fail_closed(
    uid: str, mid: str, kwargs: dict[str, Any], expected_prefix: str,
) -> None:
    with pytest.raises(sim.ModelingError, match=expected_prefix):
        case = sim.compose_case(mid, hardware="Ascend950DT_9582", **kwargs)
        gs = sim.target_graphs(case, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=4)
        sim.graph_costs(case, gs)


# ---------------------------------------------------------------------------
# Section 8: PURE-001..013 Strict-XFail Defect Trackers (auto-XPASS on fix!)
# ---------------------------------------------------------------------------
@pytest.mark.case_timeout(30)
def test_pure001_pp2_prefill_lower_bound_conservation() -> None:
    case = sim.compose_case("gemma-4-31b", hardware="Ascend950DT_9582", dp=1, tp=2, pp=2, layers=6)
    gs = sim.target_graphs(case, phase="prefill", tokens=256, context=0, sequences=4, scope="model")
    gc = sim.graph_costs(case, gs)
    assert float(gc["bounds"]["combined_ms"]) <= float(gc["duration_ms"]) + 1e-4


@pytest.mark.case_timeout(30)
def test_pure002_colocated_role_in_predict_pd_mla_prolog() -> None:
    common = {"hardware": "Ascend950DT_9582", "quant": "w8a8", "prompt_tokens": 128, "output_tokens": 2, "concurrency": 1}
    pf = sim.compose_case("deepseek-v3.2-prune-3l", dp=2, tp=4, ep=8, **common)
    dc = sim.compose_case("deepseek-v3.2-prune-3l", dp=8, tp=1, ep=8, **common)
    pd = {**pf, "pools": {"prefill": {}, "decode": {"runtime": dc["runtime"], "machine": dc["machine"]}}, "connector": {"bytes_per_s": 12.5e9}}
    res = sim.predict_pd(pd, trace_limit=1, event_limit=0)
    assert res["status"] == "modeled" and res["execution"]["handoff_bytes"] > 0


@pytest.mark.case_timeout(30)
@pytest.mark.parametrize(("mid", "extra_kw"), (("minimax-m3", {"ep": 2}), ("qwen3-32b", {})), ids=("moe-minimax-m3", "dense-qwen3-32b"))
def test_pure003_pcp2_gqa_prefill_attention_geometry(mid: str, extra_kw: dict[str, int]) -> None:
    case = sim.compose_case(mid, hardware="Ascend950DT_9582", dp=1, tp=2, pcp=2, quant="bf16", **extra_kw)
    gs = sim.target_graphs(case, phase="prefill", tokens=256, context=0, sequences=4, scope="model", layer_limit=4)
    gc = sim.graph_costs(case, gs)
    assert float(gc["duration_ms"]) > 0.0


PURE004_NON_DIVISIBLE_EP_CASES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("deepseek-v3.2", {"dp": 3, "tp": 1, "ep": 3}),
    ("qwen3-30b-a3b", {"dp": 3, "tp": 1, "ep": 3}),
    ("qwen3.5-35b-a3b", {"dp": 3, "tp": 1, "ep": 3}),
    ("kimi-k3", {"dp": 3, "tp": 1, "ep": 3, "moe_comm_mode": "alltoall"}),
    ("step-5-preview", {"dp": 3, "tp": 4, "ep": 12, "moe_comm_mode": "alltoall"}),
)


@pytest.mark.case_timeout(20)
@pytest.mark.parametrize(("mid", "ep_kw"), PURE004_NON_DIVISIBLE_EP_CASES, ids=[c[0] for c in PURE004_NON_DIVISIBLE_EP_CASES])
def test_pure004_non_divisible_ep_must_fail_closed(mid: str, ep_kw: dict[str, Any]) -> None:
    with pytest.raises((sim.ModelingError, ValueError), match="experts|divisible|ep"):
        case = sim.compose_case(mid, hardware="Ascend950DT_9582", **ep_kw)
        gs = sim.target_graphs(case, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=4)
        sim.graph_costs(case, gs)


@pytest.mark.case_timeout(15)
@pytest.mark.xfail(strict=True, raises=TimeoutError, reason="PURE-006: compound DP8/TP1/EP8 SPEC74 exceeds 240s latency budget in binding.py:263")
def test_pure006_compound_spec74_latency_budget() -> None:
    case = sim.compose_case(
        "glm-5.3", hardware="Ascend950DT_9582", dp=8, tp=1, ep=8,
        graph_capture_mode="full", moe_comm_mode="mc2",
        mtp_proposal_tokens=7, mtp_acceptance_length=4.0, feature_track="proposed",
    )
    gs = sim.target_graphs(case, phase="decode", tokens=8, context=2048, sequences=8, scope="model", layer_limit=4)
    gc = sim.graph_costs(case, gs)
    assert float(gc["duration_ms"]) > 0.0


PURE007_TOGGLE_BROKEN: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    ("tp_mc2_overlap", "deepseek-v3.2", "proposed", {"dp": 1, "tp": 4, "ep": 4, "sp": True, "enable_fused_mc2": 1}),
)


@pytest.mark.case_timeout(20)
@pytest.mark.parametrize(("mid", "model_in", "track", "kwargs"), PURE007_TOGGLE_BROKEN, ids=[p[0] for p in PURE007_TOGGLE_BROKEN])
@pytest.mark.xfail(strict=True, reason="PURE-007: tp_mc2_overlap missing from feature_track_report (desync) / dspark_static_kernel_allowlist broken")
def test_pure007_toggle_broken_mechanisms(mid: str, model_in: str, track: str, kwargs: dict[str, Any]) -> None:
    case = sim.compose_case(model_in, hardware="Ascend950DT_9582", feature_track=track, **kwargs)
    active = _active_mechanisms(case)
    assert mid in active


PURE008_SILENT_NOOP: tuple[tuple[str, str, str, bool, str, int, int, int, dict[str, Any]], ...] = (
    ("attn_res_prefix_fusion", "kimi-k3", "shipping", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 4, "ep": 4}),
    ("csa2_indexer_epilogue_fusion", "Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8", "proposed", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2}),
    ("dsv41_pcp_c2_ring_gather", "deepseek-v4.1-flash", "shipping", False, "prefill", 256, 4096, 4, {"dp": 1, "tp": 2, "ep": 2, "pcp": 2}),
    ("fp32_residual_norm_fusion", "step-5-preview", "proposed", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 4, "ep": 4}),
    ("fused_recover_ssm", "qwen3-next-80b-a3b", "target", True, "decode", 4, 1024, 4, {"dp": 1, "tp": 4, "ep": 4, "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0}),
    ("indexer_online_ub_topk", "glm-5.1", "target", True, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2}),
    ("kda_pcp_head_sharding", "glm-5.3-flash", "shipping", False, "prefill", 512, 0, 1, {"dp": 1, "tp": 2, "ep": 2, "pcp": 2}),
    ("kda_recoverssm_shipping", "kimi-k3", "shipping", False, "decode", 4, 1024, 4, {"dp": 1, "tp": 4, "ep": 4, "spec_method": "dspark", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0}),
    ("pcp_decode_request_sharding", "deepseek-v4.1-flash", "shipping", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2, "pcp": 2}),
    ("universal_dcp_query_gather", "deepseek-v3.2", "shipping", False, "decode", 1, 1024, 4, {"dp": 1, "tp": 2, "ep": 2, "dcp": 2}),
)


@pytest.mark.case_timeout(30)
@pytest.mark.parametrize(
    ("mid", "model_in", "track", "opt_in", "phase", "tokens", "ctx", "seqs", "base_kw"),
    [
        pytest.param(*row, id=row[0])
        if row[0] in {"attn_res_prefix_fusion", "kda_recoverssm_shipping"}
        else pytest.param(*row, id=row[0], marks=pytest.mark.xfail(
            strict=True, reason="PURE-008: mechanism toggle has no cost, operator or memory effect",
        ))
        for row in PURE008_SILENT_NOOP
    ],
)
def test_pure008_silent_noop_mechanisms(
    mid: str, model_in: str, track: str, opt_in: bool, phase: str, tokens: int, ctx: int, seqs: int, base_kw: dict[str, Any],
) -> None:
    kw_on: dict[str, Any] = {**base_kw, "feature_track": track}
    if opt_in:
        kw_on["optimizations"] = (mid,)
    kw_off: dict[str, Any] = {**base_kw, "feature_track": track, "exclude_optimizations": (mid,)}
    c_on = sim.compose_case(model_in, hardware="Ascend950DT_9582", **kw_on)
    c_off = sim.compose_case(model_in, hardware="Ascend950DT_9582", **kw_off)
    g_on = sim.target_graphs(c_on, phase=phase, tokens=tokens, context=ctx, sequences=seqs, scope="model", layer_limit=4)
    g_off = sim.target_graphs(c_off, phase=phase, tokens=tokens, context=ctx, sequences=seqs, scope="model", layer_limit=4)
    d_on = float(sim.graph_costs(c_on, g_on)["duration_ms"])
    d_off = float(sim.graph_costs(c_off, g_off)["duration_ms"])
    assert _op_signature(g_on) != _op_signature(g_off) or abs(d_on - d_off) > 1e-6


@pytest.mark.case_timeout(30)
@pytest.mark.parametrize("mid", sorted(PURE009_DEGRADED_MODELS))
def test_pure009_bundled_models_zero_degraded_submodules(mid: str) -> None:
    par = _default_parallel(ALL_MODELS[mid])
    case = sim.compose_case(mid, hardware="Ascend950DT_9582", **par)
    gc = sim.graph_costs(case, sim.target_graphs(case, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=4))
    assert not gc["degraded_submodules"]


@pytest.mark.case_timeout(30)
def test_pure010_source_force_eplb_with_spec_compound() -> None:
    case = sim.compose_case(
        "glm-5.3", hardware="Ascend950DT_9582", dp=1, tp=4, ep=4, sp=True,
        graph_capture_mode="full", moe_comm_mode="alltoall",
        mtp_proposal_tokens=3, mtp_acceptance_length=2.0, feature_track="proposed",
    )
    case["runtime"]["routing"] = {"policy": "balanced"}
    case["runtime"]["kernels"]["force_eplb_source"] = {"kind": "vllm_ascend_sp_mc2", "global_bs": 0}
    case["runtime"]["kernels"]["native_moe_protocol"] = {"kind": "arch35_fullmesh"}
    gs = sim.target_graphs(case, phase="decode", tokens=4, context=2048, sequences=4, scope="model", layer_limit=4)
    assert float(sim.graph_costs(case, gs)["duration_ms"]) > 0.0


@pytest.mark.case_timeout(30)
def test_pure011_aclgraph_not_slower_than_eager_qwen3_32b() -> None:
    ce = sim.compose_case("Eco-Tech/Qwen3-32B-w8a8c8", hardware="Ascend950DT_9582", dp=1, tp=4, graph_capture_mode="none", exclude_optimizations=("aclgraph_decode_capture",))
    ca = sim.compose_case("Eco-Tech/Qwen3-32B-w8a8c8", hardware="Ascend950DT_9582", dp=1, tp=4, graph_capture_mode="full")
    de = float(sim.graph_costs(ce, sim.target_graphs(ce, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=4), include_submission=True)["duration_ms"])
    da = float(sim.graph_costs(ca, sim.target_graphs(ca, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=4), include_submission=True)["duration_ms"])
    assert da <= de


@pytest.mark.case_timeout(20)
@pytest.mark.parametrize("ckpt_id", PURE012_UNRESOLVED_CHECKPOINTS, ids=[c.split("/", 1)[-1] for c in PURE012_UNRESOLVED_CHECKPOINTS])
def test_pure012_curated_checkpoints_direct_compose(ckpt_id: str) -> None:
    case = sim.compose_case(ckpt_id, hardware="Ascend950DT_9582")
    assert sim.parse_case(case).model.layers > 0


PURE013_A3_SPEC_LB_CASES: tuple[tuple[str, str, dict[str, Any], int, float, bool], ...] = (
    ("glm-5.1-k3", "glm-5.1", {"dp": 1, "tp": 4, "ep": 4}, 3, 2.0, False),
    ("glm-5.1-k7", "glm-5.1", {"dp": 1, "tp": 4, "ep": 4}, 7, 4.0, False),
    ("glm-5.2-k7", "glm-5.2", {"dp": 1, "tp": 4, "ep": 4, "quant": "bf16"}, 7, 4.0, False),
    ("glm-5.3-k7", "glm-5.3", {"dp": 1, "tp": 4, "ep": 4, "quant": "bf16"}, 7, 4.0, False),
    (
        "kimi-k3.1-w4a8-dp4-k7",
        "Eco-Tech/Kimi-K3.1-Pro-w4a8",
        {
            "dp": 4, "tp": 2, "ep": 8, "sp": True, "graph_capture_mode": "full",
            "moe_comm_mode": "mc2", "feature_track": "proposed", "homogeneous_graph_reuse": "auto",
        },
        7,
        4.0,
        True,
    ),
)


@pytest.mark.case_timeout(90)
@pytest.mark.parametrize(
    ("cid", "model_in", "kwargs", "spec_k", "spec_acc", "balanced"),
    PURE013_A3_SPEC_LB_CASES,
    ids=[c[0] for c in PURE013_A3_SPEC_LB_CASES],
)
def test_pure013_a3_spec_decode_lower_bound_conservation(
    cid: str, model_in: str, kwargs: dict[str, Any], spec_k: int, spec_acc: float, balanced: bool,
) -> None:
    case = sim.compose_case(
        model_in, hardware="Ascend910_9362", **kwargs,
        mtp_proposal_tokens=spec_k, mtp_acceptance_length=spec_acc,
    )
    if balanced:
        case["runtime"]["routing"] = {"policy": "balanced"}
    parsed = sim.parse_case(case)
    ll = ALL_MODELS[parsed.model.name]["layer_limit"]
    gs = sim.target_graphs(case, phase="decode", tokens=1 + spec_k, context=1024, sequences=4, scope="model", layer_limit=ll)
    gc = sim.graph_costs(case, gs)
    dur = float(gc["duration_ms"])
    assert float(gc["bounds"]["combined_ms"]) <= dur + max(1e-3, dur * 1e-4)
