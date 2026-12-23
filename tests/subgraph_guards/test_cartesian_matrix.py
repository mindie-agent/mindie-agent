# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet Cartesian matrix guard suite across production sim registries.

Locks programmatic coverage across:
  - Axis 1: All sealed manifest HW SKUs + Ascend950DT TileLang overlay + CANN 9.3 ABI
  - Axis 2: All production model configs (mindie_agent/sim/_data/model_configs/*.json)
  - Axis 3: All curated checkpoints (curated_checkpoints.json) + BF16 baseline per model
  - Axis 4: Single + compound multi-axis parallelism (TP/DP/EP/SP/PCP/DCP/PP/PD/DiT)
  - Axis 5: Clean-sheet optimization & feature toggles (ACLGraph, MC2, SP, MSO, PCP, DCP, EPLB, SSM)
  - Axis 6: Execution regimes (prefill, decode eager vs ACLGraph, MC2 vs AllToAll, Spec 3->2 & 7->4)
  - Axis 7: Physically pruned fail-closed diagnostics across quant/ISA/parallel/speculation/admission
"""
from __future__ import annotations

import json
import math
from typing import Any

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim import feature_mechanisms as fm
from mindie_agent.sim.backends import ascend_profiles
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.model_catalog import CONFIG_DIR, load_model
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.primitives.loader import load_manifest
from mindie_agent.sim.primitives.tilelang import load_tilelang_calibration
from mindie_agent.sim.resolve import STACK_PROFILE_RULES, TRAIT_IMPLEMENTATION_RULES
from mindie_agent.sim.schema.common import ModelingError, UnsupportedDcpError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from tests.subgraph_guards._helpers import (
    MANIFEST_SKUS,
    SKU_A2,
    SKU_A3_9362,
    SKU_A5_DT,
    DecodeRequest,
    DenoiseRequest,
    PrefillRequest,
    VerifyRequest,
    assert_conserved_report,
    build_clean_graph,
    build_spec,
    compile_clean_step,
    evaluate_clean_modeling,
    flat_nodes,
    pd_handoff_plan,
    resolve_contracts,
)

DATA_DIR = CONFIG_DIR.parent
ALL_SKUS: tuple[tuple[str, str], ...] = tuple((sku, arch.lower()) for sku, arch in MANIFEST_SKUS)
SKU_TO_ARCH = dict(ALL_SKUS)
A5_ONLY_QUANT_TOKENS = ("mxfp4", "mxfp8", "mxfp", "fp8", "hifp8", "hifloat8", "w4a4")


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
    if len(plans) <= 4:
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
    return min(len(plans), max(last_new + 1, 2), 6)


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


def _valid_tp(meta: dict[str, Any], candidates: tuple[int, ...] = (4, 2, 1)) -> int:
    h = meta["num_heads"]
    kv = meta["num_kv_heads"] or h
    for tp in candidates:
        if h % tp == 0 and (kv % tp == 0 if kv >= tp else tp % kv == 0):
            return tp
    return 1


def _default_parallel(meta: dict[str, Any]) -> dict[str, int]:
    if meta["is_dit"]:
        return {"dp": 1, "tp": 1, "ep": 1}
    # V4.1 Flash BF16 needs >=64 local query heads on A5. Step 5
    # compressed attention requires exactly one local KV head.
    if meta["model_id"] == "deepseek-v4.1-flash":
        return {"dp": 2, "tp": 1, "ep": 2}
    if meta["model_id"] == "step-5-preview":
        return {"dp": 1, "tp": 4, "ep": 4}
    tp = _valid_tp(meta, (2, 1))
    if meta["is_moe"]:
        ep = 4 if meta["num_experts"] % 4 == 0 else (2 if meta["num_experts"] % 2 == 0 else 1)
        dp = ep // tp if ep >= tp and ep % tp == 0 else 1
        if ep > 1 and (dp * tp) % ep != 0:
            dp, tp = ep, 1
        return {"dp": dp, "tp": tp, "ep": ep}
    return {"dp": 1, "tp": tp, "ep": 1}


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


def _assert_memory_invariants(case: sim.Case, *, is_dit: bool) -> Memory:
    mem = Memory(case)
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


# ---------------------------------------------------------------------------
# Section 1: Registry Completeness, CANN 9.3 ABI, TileLang Overlay
# ---------------------------------------------------------------------------
@pytest.mark.case_timeout(20)
def test_cartesian_registry_completeness_abi_and_tilelang_overlay() -> None:
    assert len(ALL_SKUS) == len(SKU_TO_ARCH)
    assert set(SKU_TO_ARCH) == set(load_manifest()["tables"])
    assert len(ascend_profiles()) >= 6
    assert len(ALL_MODELS) >= 46
    assert len(CURATED_CHECKPOINTS) >= 71
    vllm_raw = json.loads((DATA_DIR / "stacks" / "vllm_ascend.json").read_text(encoding="utf-8"))
    vllm_mids = {b["mechanism_id"] for b in vllm_raw["bindings"]}
    assert len(vllm_mids) == 34
    assert len(fm.MECHANISM_CATALOG) == 38
    assert len(set(fm.MECHANISM_CATALOG) - vllm_mids) == 4
    assert STACK_PROFILE_RULES and TRAIT_IMPLEMENTATION_RULES

    reg = default_abi_registry()
    assert reg is not None
    for arch in ("a2", "a3", "a5"):
        abi = json.loads((DATA_DIR / "abi" / f"cann_abi_matrix_{arch}.json").read_text(encoding="utf-8"))
        entries = abi["entries"]
        assert len(entries) > 0
        assert all(entry["symbol_or_kernel"] for entry in entries)

    tl_cal = load_tilelang_calibration("npu_arch_3510")
    assert tl_cal.arch_preset == "npu_arch_3510"
    dt_case = resolve_contracts(build_spec("deepseek-v4.1-flash", SKU_A5_DT, tp=1, ep=1, feature_track="proposed")).case
    die_dp = datapath_for_die(dt_case.machine.dies[0])
    assert tl_cal.observed_silicon == die_dp.sku
    assert 0 < tl_cal.ub_ceiling_bytes(uses_simt=False) <= dict(die_dp.buffers)["ub"]
    assert 0.0 < tl_cal.cube_attainment("bf16") <= 1.0
    assert 0.0 < tl_cal.cube_attainment("mxfp8", blockscaled=True) <= 1.0


# ---------------------------------------------------------------------------
# Section 2: Axis 1 x Axis 2 x Axis 3 — All Models x All SKUs + All Curated Checkpoints
# ---------------------------------------------------------------------------
def _build_s1_model_cells() -> list[Any]:
    return [
        pytest.param(mid, sku, id=f"s1-bf16-{mid}-{sku}")
        for mid in sorted(ALL_MODELS)
        for sku, _arch in ALL_SKUS
    ]


S1_MODEL_CELLS = _build_s1_model_cells()


@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(("mid", "sku"), S1_MODEL_CELLS)
def test_cartesian_all_models_x_all_skus_matrix(mid: str, sku: str) -> None:
    meta = ALL_MODELS[mid]
    is_dit = meta["is_dit"]
    par = _default_parallel(meta)
    stack = "diffusion_native" if is_dit else "vllm_ascend"
    layers = None if mid == "kimi-k3.1" else meta["layer_limit"]
    block_size = None
    spec = build_spec(
        mid,
        sku,
        dp=par["dp"],
        tp=par["tp"],
        ep=par["ep"],
        quant="bf16",
        stack=stack,
        layers=layers,
        block_size=block_size,
        prompt_tokens=512 if is_dit else 128,
        output_tokens=1 if is_dit else 16,
        concurrency=1 if is_dit else 4,
    )
    if meta["is_draft"] or mid == "bailing-v3":
        # A catalog asset may be an auxiliary draft or an unmerged
        # architecture. Both must be rejected as a serving target.
        expected = "model_standalone_draft_unsupported" if meta["is_draft"] else "model_shipping_architecture_unmerged"
        with pytest.raises(ModelingError, match=expected):
            resolve_contracts(spec)
        assert load_model(mid).layer_plans
        return
    contracts = resolve_contracts(spec)
    _assert_memory_invariants(contracts.case, is_dit=is_dit)
    if is_dit:
        built = build_clean_graph(spec, DenoiseRequest(bs=1, latent_tokens=512))
        assert built.kv_pool_num_blocks == 0
        assert flat_nodes(built.nodes_by_rank)
    else:
        pf = build_clean_graph(spec, PrefillRequest(bs=max(2, par["dp"]), prompt_len=64))
        dc = build_clean_graph(spec, DecodeRequest(bs=max(4, par["dp"]), ctx=1024))
        assert flat_nodes(pf.nodes_by_rank) and flat_nodes(dc.nodes_by_rank)


@pytest.mark.case_timeout(30)
@pytest.mark.parametrize("ckpt_id", sorted(CURATED_CHECKPOINTS), ids=lambda c: c.split("/", 1)[-1])
def test_cartesian_all_curated_checkpoints_descriptor_integrity(ckpt_id: str) -> None:
    slot = lookup_curated_checkpoint(ckpt_id)
    assert slot.present, ckpt_id
    qmap = slot.value
    assert qmap.provenance.checkpoint_id == ckpt_id
    qspec = quant_spec_from_checkpoint_map(qmap)
    assert qspec.name
    assert qspec.matrix_bytes(128, 128, "linear") > 0


# ---------------------------------------------------------------------------
# Section 3: Axis 4 — Single & Compound Multi-Axis Parallelism + DiT 12/12
# ---------------------------------------------------------------------------
DENSE_PARALLEL_TOPOS: tuple[tuple[str, dict[str, Any]], ...] = (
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

MOE_PARALLEL_TOPOS: tuple[tuple[str, dict[str, Any]], ...] = (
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
    ("PP2_x_DP2_TP2_EP4", {"dp": 2, "tp": 2, "ep": 4, "pp": 2}),
    ("PCP2_x_TP2_EP2", {"dp": 1, "tp": 2, "ep": 2, "pcp": 2}),
    ("DCP2_x_TP2_EP2", {"dp": 1, "tp": 2, "ep": 2, "dcp": 2}),
    (
        "COMPOUND_DP4_TP2_EP8_SP_ACL_MC2_SPEC32",
        {
            "dp": 4, "tp": 2, "ep": 8, "sp": True, "graph_capture": "full",
            "moe_comm_mode": "mc2", "fused_mc2": 1, "spec_method": "mtp",
            "proposal_tokens": 3, "acceptance_length": 2.0, "feature_track": "proposed",
        },
    ),
    (
        "COMPOUND_DP4_TP2_EP8_SP_ACL_MC2_SPEC74",
        {
            "dp": 4, "tp": 2, "ep": 8, "sp": True, "graph_capture": "full",
            "moe_comm_mode": "mc2", "fused_mc2": 1, "spec_method": "mtp",
            "proposal_tokens": 7, "acceptance_length": 4.0, "feature_track": "proposed",
        },
    ),
)

PARALLEL_REPRESENTATIVE_MODELS: tuple[tuple[str, bool, str], ...] = (
    ("qwen3-32b", False, SKU_A5_DT),
    ("qwen3.5-27b", False, SKU_A5_DT),
    ("qwen3-30b-a3b", True, SKU_A5_DT),
    ("deepseek-v3.2", True, SKU_A5_DT),
    ("qwen3.5-35b-a3b", True, SKU_A5_DT),
    ("glm-5.1", True, SKU_A3_9362),
    ("minimax-m3", True, SKU_A5_DT),
    ("kimi-k2", True, SKU_A5_DT),
)


def _build_s2_cells() -> list[Any]:
    cells: list[Any] = []
    for mid, is_moe, sku in PARALLEL_REPRESENTATIVE_MODELS:
        meta = ALL_MODELS[mid]
        topos = MOE_PARALLEL_TOPOS if is_moe else DENSE_PARALLEL_TOPOS
        for label, tspec in topos:
            tp = int(tspec.get("tp", 1))
            ep = int(tspec.get("ep", 1))
            if meta["num_heads"] % tp != 0:
                continue
            kv = meta["num_kv_heads"] or meta["num_heads"]
            if not (kv % tp == 0 if kv >= tp else tp % kv == 0):
                continue
            if ep > 1 and meta["num_experts"] % ep != 0:
                continue
            if tspec.get("proposal_tokens") and not meta["has_optional_draft"]:
                continue
            cells.append(pytest.param(mid, sku, label, tspec, id=f"s2-{mid}-{sku}-{label}"))
    return cells


S2_PARALLEL_CELLS = _build_s2_cells()


@pytest.mark.case_timeout(60)
@pytest.mark.parametrize(("mid", "sku", "topo_label", "topo_spec"), S2_PARALLEL_CELLS)
def test_cartesian_parallelism_and_compound_matrix(
    mid: str, sku: str, topo_label: str, topo_spec: dict[str, Any],
) -> None:
    meta = ALL_MODELS[mid]
    dp = int(topo_spec.get("dp", 1))
    tp = int(topo_spec.get("tp", 1))
    pp = int(topo_spec.get("pp", 1))
    spec_k = int(topo_spec.get("proposal_tokens") or 0)
    spec_acc = topo_spec.get("acceptance_length")
    layers = 4 if pp > 1 else min(meta["layer_limit"], 4)
    spec = build_spec(mid, sku, layers=layers, quant="bf16", **topo_spec)
    dcp = int(topo_spec.get("dcp", 1))
    if dcp > 1 and (not meta["has_mla"] or dcp > tp):
        with pytest.raises(UnsupportedDcpError, match="dcp_requires_mla_or_sfa_sparse_and_dcp_le_tp"):
            resolve_contracts(spec)
        return
    contracts = resolve_contracts(spec)
    _assert_memory_invariants(contracts.case, is_dit=False)

    req = (
        VerifyRequest(bs=max(4, dp), ctx=1024, proposal_tokens=spec_k, accepted_tokens=int(spec_acc or 2))
        if spec_k > 0
        else DecodeRequest(bs=max(4, dp), ctx=1024)
    )
    built = build_clean_graph(spec, req)
    assert len(built.nodes_by_rank) == dp
    nodes = flat_nodes(built.nodes_by_rank)
    if pp > 1:
        stages = {n.stage for n in nodes if n.layer_idx >= 0}
        assert len(stages) >= 2
    if dp > 1 and tp == 1:
        assert not any(n.semantic_kind == "allreduce" for n in nodes)
    if spec_k > 0:
        q_len, emitted = _resolve_speculative_tokens(contracts.case, tokens_per_seq=None, emitted_tokens_per_seq=None)
        assert q_len == spec_k + 1
        assert math.isclose(emitted, float(spec_acc) + 1.0, rel_tol=1e-6)
        assert any(n.semantic_kind == "acceptance" for n in nodes)


DIT_PARALLEL_CASES: tuple[tuple[str, dict[str, int], dict[str, str]], ...] = (
    ("DiT_DP1_TP1", {"dp": 1, "tp": 1, "pcp": 1}, {}),
    ("DiT_DP2_TP1", {"dp": 2, "tp": 1, "pcp": 1}, {}),
    ("DiT_DP1_TP2", {"dp": 1, "tp": 2, "pcp": 1}, {}),
    ("DiT_DP1_TP4", {"dp": 1, "tp": 4, "pcp": 1}, {}),
    ("DiT_Ulysses2", {"dp": 1, "tp": 1, "pcp": 2}, {"ulysses_degree": "2"}),
    ("DiT_Ring2", {"dp": 1, "tp": 1, "pcp": 2}, {"ring_degree": "2"}),
    ("DiT_Ulysses2_x_Ring2", {"dp": 1, "tp": 1, "pcp": 4}, {"ulysses_degree": "2", "ring_degree": "2"}),
    ("DiT_CFG2", {"dp": 1, "tp": 1, "pcp": 2}, {"cfg_parallel": "2"}),
    ("DiT_DP2_TP2_Ulysses2", {"dp": 2, "tp": 2, "pcp": 2}, {"ulysses_degree": "2"}),
    ("DiT_DP2_CFG2_Ulysses2", {"dp": 2, "tp": 1, "pcp": 4}, {"cfg_parallel": "2", "ulysses_degree": "2"}),
    ("DiT_TeaCache", {"dp": 1, "tp": 1, "pcp": 1}, {"dit_cache_method": "teacache", "teacache_rel_l1_thresh": "0.07", "teacache_warmup_steps": "2"}),
    ("DiT_BlockSparse", {"dp": 1, "tp": 1, "pcp": 1}, {"sparse_attention_method": "block_sparse", "sparse_attention_block_size": "128", "sparse_attention_keep_blocks": "3"}),
)


@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(("topo_label", "parallel", "diffusion_options"), DIT_PARALLEL_CASES, ids=[c[0] for c in DIT_PARALLEL_CASES])
def test_cartesian_dit_a8_12_topologies(
    topo_label: str, parallel: dict[str, int], diffusion_options: dict[str, str],
) -> None:
    spec = build_spec(
        "hunyuan-video-dit",
        SKU_A5_DT,
        dp=parallel["dp"],
        tp=parallel["tp"],
        pcp=parallel["pcp"],
        stack="diffusion_native",
        layers=4,
        prompt_tokens=512,
        output_tokens=1,
        concurrency=1,
        diffusion_options=diffusion_options or None,
    )
    contracts = resolve_contracts(spec)
    _assert_memory_invariants(contracts.case, is_dit=True)
    cfg_scale = int(diffusion_options.get("cfg_parallel", "1"))
    compiled = compile_clean_step(
        spec,
        DenoiseRequest(bs=parallel["dp"], latent_tokens=512, cfg_scale_factor=cfg_scale),
        evaluate=True,
    )
    assert compiled.span_ns > 0
    assert compiled.build_result.kv_pool_num_blocks == 0


# ---------------------------------------------------------------------------
# Section 4: Axis 5 — Clean-Sheet Optimization Toggles ON-vs-OFF
# ---------------------------------------------------------------------------
TOGGLE_CASES: tuple[tuple[str, str, str, dict[str, Any], dict[str, Any], str], ...] = (
    ("aclgraph_decode_capture", "deepseek-v2-lite", SKU_A5_DT, {"dp": 1, "tp": 2, "ep": 2, "graph_capture": "full"}, {"dp": 1, "tp": 2, "ep": 2, "graph_capture": "eager"}, "decode"),
    ("mc2_vs_alltoall", "deepseek-v3.2", SKU_A5_DT, {"dp": 4, "tp": 2, "ep": 8, "moe_comm_mode": "mc2", "fused_mc2": 1}, {"dp": 4, "tp": 2, "ep": 8, "moe_comm_mode": "alltoall", "fused_mc2": 0}, "decode"),
    ("sequence_parallel", "qwen3-32b", SKU_A5_DT, {"dp": 1, "tp": 4, "sp": True}, {"dp": 1, "tp": 4, "sp": False}, "decode"),
    ("shared_expert_mso", "deepseek-v3.2", SKU_A3_9362, {"dp": 4, "tp": 2, "ep": 8, "quant": "w8a8", "moe_comm_mode": "alltoall", "fused_mc2": 0, "multistream_shared_expert": True}, {"dp": 4, "tp": 2, "ep": 8, "quant": "w8a8", "moe_comm_mode": "alltoall", "fused_mc2": 0, "multistream_shared_expert": False}, "decode"),
    ("sfa_dcp_sharded_indexer", "deepseek-v3.2", SKU_A5_DT, {"dp": 1, "tp": 2, "ep": 2, "dcp": 2, "sfa_dcp_sharded_indexer": True}, {"dp": 1, "tp": 2, "ep": 2, "dcp": 2, "sfa_dcp_sharded_indexer": False}, "decode"),
    ("pcp_o_proj_weight_sharding", "deepseek-v2-lite", SKU_A5_DT, {"dp": 1, "tp": 2, "ep": 2, "pcp": 2, "pcp_o_proj_weight_sharding": True}, {"dp": 1, "tp": 2, "ep": 2, "pcp": 2, "pcp_o_proj_weight_sharding": False}, "prefill"),
    ("force_eplb", "qwen3-30b-a3b", SKU_A5_DT, {"dp": 1, "tp": 4, "ep": 4, "sp": True, "moe_comm_mode": "mc2", "force_eplb": True}, {"dp": 1, "tp": 4, "ep": 4, "sp": True, "moe_comm_mode": "mc2", "force_eplb": False}, "decode"),
    ("recover_ssm", "qwen3.5-35b-a3b", SKU_A5_DT, {"dp": 1, "tp": 4, "ep": 4, "spec_method": "mtp", "proposal_tokens": 3, "acceptance_length": 2.0, "recover_ssm": True, "stack_pin": "nightly"}, {"dp": 1, "tp": 4, "ep": 4, "spec_method": "mtp", "proposal_tokens": 3, "acceptance_length": 2.0, "recover_ssm": False, "stack_pin": "nightly"}, "verify"),
)


@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(("name", "mid", "sku", "kw_on", "kw_off", "phase"), TOGGLE_CASES, ids=[c[0] for c in TOGGLE_CASES])
def test_cartesian_clean_sheet_feature_toggles_on_vs_off(
    name: str, mid: str, sku: str, kw_on: dict[str, Any], kw_off: dict[str, Any], phase: str,
) -> None:
    s_on = build_spec(mid, sku, layers=4, **kw_on)
    s_off = build_spec(mid, sku, layers=4, **kw_off)
    assert s_on.spec_digest != s_off.spec_digest
    req = (
        PrefillRequest(bs=2, prompt_len=128)
        if phase == "prefill"
        else VerifyRequest(bs=4, ctx=1024, proposal_tokens=3, accepted_tokens=2)
        if phase == "verify"
        else DecodeRequest(bs=4, ctx=1024)
    )
    c_on = compile_clean_step(s_on, req, evaluate=True)
    c_off = compile_clean_step(s_off, req, evaluate=True)
    assert c_on.span_ns > 0 and c_off.span_ns > 0
    assert (
        c_on.resolved_digest != c_off.resolved_digest
        or c_on.realized_execution_sha256 != c_off.realized_execution_sha256
    ), f"{name} produced identical resolved and realized execution digests"


# ---------------------------------------------------------------------------
# Section 5: Axis 6 — Execution Regimes (ACLGraph, Comm, Spec 3->2 & 7->4)
# ---------------------------------------------------------------------------
REGIME_CASES: tuple[tuple[str, str, str, bool], ...] = (
    ("A1", "qwen3.5-27b", SKU_A5_DT, False),
    ("A2", "qwen3-30b-a3b", SKU_A5_DT, True),
    ("A3", "deepseek-v3", SKU_A5_DT, True),
    ("A3", "glm-5.1", SKU_A3_9362, True),
    ("A4", "deepseek-v3.2", SKU_A5_DT, True),
    ("A5", "qwen3.5-35b-a3b", SKU_A5_DT, True),
    ("A5", "qwen3-next-80b-a3b", SKU_A3_9362, True),
    ("A6", "kimi-k2", SKU_A5_DT, True),
    ("A7", "minimax-m3", SKU_A5_DT, True),
    ("A7", "step-5-preview", SKU_A5_DT, True),
)


@pytest.mark.case_timeout(90)
@pytest.mark.parametrize(("arch_id", "mid", "sku", "is_moe"), REGIME_CASES, ids=[f"{a}-{m}-{s}" for a, m, s, _ in REGIME_CASES])
def test_cartesian_execution_regimes(arch_id: str, mid: str, sku: str, is_moe: bool) -> None:
    meta = ALL_MODELS[mid]
    par = {"dp": 1, "tp": 4, "ep": 4} if is_moe else {"dp": 1, "tp": 4}
    layers = min(meta["layer_limit"], 4)

    c_eager = compile_clean_step(build_spec(mid, sku, **par, graph_capture="eager", layers=layers), DecodeRequest(bs=4, ctx=1024), evaluate=True)
    c_acl = compile_clean_step(build_spec(mid, sku, **par, graph_capture="full", layers=layers), DecodeRequest(bs=4, ctx=1024), evaluate=True)
    assert c_eager.span_ns > 0 and c_acl.span_ns > 0
    assert c_acl.span_ns <= c_eager.span_ns + max(100_000, int(c_eager.span_ns * 0.05))

    if is_moe:
        c_a2a = compile_clean_step(build_spec(mid, sku, **par, moe_comm_mode="alltoall", fused_mc2=0, layers=layers), DecodeRequest(bs=4, ctx=1024), evaluate=True)
        c_mc2 = compile_clean_step(build_spec(mid, sku, **par, moe_comm_mode="mc2", fused_mc2=1, layers=layers), DecodeRequest(bs=4, ctx=1024), evaluate=True)
        assert c_a2a.span_ns > 0 and c_mc2.span_ns > 0

    if meta["has_optional_draft"]:
        for k, acc in ((3, 2.0), (7, 4.0)):
            sp_spec = build_spec(
                mid, sku, **par, spec_method="mtp", proposal_tokens=k,
                acceptance_length=acc, layers=layers,
            )
            c_sp = compile_clean_step(
                sp_spec,
                VerifyRequest(bs=4, ctx=1024, proposal_tokens=k, accepted_tokens=int(acc)),
                evaluate=True,
            )
            assert c_sp.span_ns > 0


# ---------------------------------------------------------------------------
# Section 6: End-to-End sim.predict() & PD Handoff Conservation
# ---------------------------------------------------------------------------
E2E_PREDICT_CASES: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("qwen3-32b", SKU_A5_DT, {"dp": 2, "tp": 2, "quant": "w8a8", "sp": True, "prompt_tokens": 128, "output_tokens": 2, "concurrency": 2, "layers": 2}),
    ("qwen3.5-27b", SKU_A3_9362, {"dp": 2, "tp": 2, "quant": "w8a8", "prompt_tokens": 128, "output_tokens": 2, "concurrency": 2, "layers": 4}),
    ("qwen3-30b-a3b", SKU_A5_DT, {"dp": 4, "tp": 1, "ep": 4, "quant": "w8a8", "prompt_tokens": 128, "output_tokens": 2, "concurrency": 4, "layers": 2}),
    ("deepseek-v3.2-prune-3l", SKU_A5_DT, {"dp": 4, "tp": 2, "ep": 8, "quant": "w8a8", "prompt_tokens": 128, "output_tokens": 2, "concurrency": 4}),
)

E2E_PD_CASES: tuple[tuple[str, dict[str, int], dict[str, int], str], ...] = (
    ("qwen3-32b", {"dp": 1, "tp": 4}, {"dp": 4, "tp": 1}, "w8a8"),
    ("qwen3.5-27b", {"dp": 1, "tp": 4}, {"dp": 2, "tp": 2}, "w8a8"),
    ("deepseek-v3.2-prune-3l", {"dp": 2, "tp": 4, "ep": 8}, {"dp": 8, "tp": 1, "ep": 8}, "w8a8"),
)


@pytest.mark.case_timeout(90)
@pytest.mark.parametrize(("mid", "sku", "kwargs"), E2E_PREDICT_CASES, ids=[c[0] for c in E2E_PREDICT_CASES])
def test_cartesian_e2e_predict(mid: str, sku: str, kwargs: dict[str, Any]) -> None:
    spec = build_spec(mid, sku, **kwargs)
    res = sim.predict(spec, mode="service")
    assert isinstance(res, sim.ServicePrediction)
    assert res.ttft_ms is not None and math.isfinite(res.ttft_ms) and res.ttft_ms > 0.0
    assert res.tpot_ms is not None and math.isfinite(res.tpot_ms) and res.tpot_ms > 0.0
    assert res.throughput_tokens_per_s > 0.0
    mem = Memory(resolve_contracts(spec).case)
    for tot, payload, qmeta in zip(mem.weights, mem.weights_payload, mem.weights_quant_metadata, strict=True):
        assert abs(float(tot) - (float(payload) + float(qmeta))) <= 64.0


@pytest.mark.case_timeout(60)
@pytest.mark.parametrize(("mid", "p_par", "d_par", "quant"), E2E_PD_CASES, ids=[c[0] for c in E2E_PD_CASES])
def test_cartesian_e2e_native_pd_handoff(
    mid: str, p_par: dict[str, int], d_par: dict[str, int], quant: str,
) -> None:
    pf = resolve_contracts(
        build_spec(mid, SKU_A5_DT, quant=quant, prompt_tokens=128, output_tokens=2, concurrency=1, role="pd_prefill", ttft_slo_ms=1000.0, **p_par),
    )
    dc = resolve_contracts(
        build_spec(mid, SKU_A5_DT, quant=quant, prompt_tokens=128, output_tokens=2, concurrency=1, role="pd_decode", tpot_slo_ms=100.0, **d_par),
    )
    plan = pd_handoff_plan(pf.case, dc.case, tokens=128)
    assert plan["total_transfer_bytes"] == plan["unique_kv_bytes"] > 0


# ---------------------------------------------------------------------------
# Section 7: Axis 7 — Physically Pruned Fail-Closed Probes
# ---------------------------------------------------------------------------
FAILCLOSED_PROBES: tuple[tuple[str, str, str, dict[str, Any], str], ...] = (
    ("a3_fp8", "qwen3-32b", SKU_A3_9362, {"quant": "fp8", "tp": 2}, "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"),
    ("a3_mxfp8", "qwen3-32b", SKU_A3_9362, {"quant": "mxfp8", "tp": 2}, "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"),
    ("a3_mxfp4", "qwen3-32b", SKU_A3_9362, {"quant": "mxfp4", "tp": 2}, "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"),
    ("a2_fp8", "qwen3-32b", SKU_A2, {"quant": "fp8", "tp": 2}, "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"),
    ("a2_mxfp8", "qwen3-32b", SKU_A2, {"quant": "mxfp8", "tp": 2}, "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"),
    ("a2_mxfp4", "qwen3-32b", SKU_A2, {"quant": "mxfp4", "tp": 2}, "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"),
    ("a3_fp8_kv", "qwen3-32b", SKU_A3_9362, {"kv_cache_dtype": "fp8_e4m3", "tp": 2}, "SIM_RESOLVE_KV_DTYPE_ISA_UNSUPPORTED"),
    ("invalid_ep_partition", "qwen3-30b-a3b", SKU_A5_DT, {"dp": 1, "tp": 1, "ep": 2, "num_devices": 1}, "SIM_RESOLVE_EP_INVALID"),
    ("heads_not_div_tp5_qwen", "qwen3-32b", SKU_A5_DT, {"tp": 5}, "SIM_RESOLVE_HEADS_INDIVISIBLE"),
    ("heads_not_div_tp5_dsv32", "deepseek-v3.2", SKU_A5_DT, {"tp": 5}, "SIM_RESOLVE_HEADS_INDIVISIBLE"),
    ("heads_not_div_tp5_qwen35", "qwen3.5-27b", SKU_A5_DT, {"tp": 5}, "SIM_RESOLVE_HEADS_INDIVISIBLE"),
    ("heads_not_div_tp5_gemma", "gemma-4-26b-a4b", SKU_A5_DT, {"tp": 5}, "SIM_RESOLVE_HEADS_INDIVISIBLE"),
    ("layers_lt_pp", "deepseek-v3.2-prune-3l", SKU_A5_DT, {"tp": 2, "ep": 2, "pp": 4}, "SIM_RESOLVE_PP_EXCEEDS_LAYERS"),
    ("dcp_exceeds_domain", "qwen3-32b", SKU_A3_9362, {"tp": 2, "dcp": 4}, "SIM_RESOLVE_DCP_INVALID"),
    ("spec_method_required", "qwen3-32b", SKU_A5_DT, {"tp": 2, "proposal_tokens": 3}, "SIM_RESOLVE_SPEC_METHOD_REQUIRED"),
    ("force_eplb_bad_comm", "qwen3-30b-a3b", SKU_A5_DT, {"dp": 1, "tp": 4, "ep": 2, "sp": False, "force_eplb": True}, "force_eplb_requires_compatible_communicator"),
)


@pytest.mark.case_timeout(20)
@pytest.mark.parametrize(("probe_id", "mid", "sku", "kwargs", "expected_code"), FAILCLOSED_PROBES, ids=[p[0] for p in FAILCLOSED_PROBES])
def test_cartesian_pruned_cells_fail_closed(
    probe_id: str, mid: str, sku: str, kwargs: dict[str, Any], expected_code: str,
) -> None:
    with pytest.raises((SimDiagnosticError, sim.ModelingError, ValueError), match=expected_code):
        resolve_contracts(build_spec(mid, sku, **kwargs))


# ---------------------------------------------------------------------------
# Section 8: Conservation & Regression Locks
# ---------------------------------------------------------------------------
@pytest.mark.case_timeout(30)
def test_pp2_prefill_lower_bound_conservation() -> None:
    spec = build_spec("qwen3-32b", SKU_A5_DT, dp=1, tp=2, pp=2, layers=4)
    _compiled, receipt, report = evaluate_clean_modeling(spec, PrefillRequest(bs=4, prompt_len=256))
    assert_conserved_report(receipt, report)


@pytest.mark.case_timeout(30)
@pytest.mark.parametrize(("mid", "extra_kw"), (("qwen3-30b-a3b", {"ep": 2}), ("qwen3-32b", {})), ids=("moe-qwen3-30b-a3b", "dense-qwen3-32b"))
def test_pcp2_gqa_prefill_attention_geometry(mid: str, extra_kw: dict[str, int]) -> None:
    spec = build_spec(mid, SKU_A5_DT, dp=1, tp=2, pcp=2, quant="bf16", layers=4, **extra_kw)
    compiled = compile_clean_step(spec, PrefillRequest(bs=4, prompt_len=256), evaluate=True)
    assert compiled.span_ns > 0


@pytest.mark.case_timeout(30)
def test_aclgraph_not_slower_than_eager_qwen3_32b() -> None:
    c_eager = compile_clean_step(build_spec("qwen3-32b", SKU_A5_DT, dp=1, tp=4, quant="w8a8", graph_capture="eager", layers=4), DecodeRequest(bs=4, ctx=1024), evaluate=True)
    c_acl = compile_clean_step(build_spec("qwen3-32b", SKU_A5_DT, dp=1, tp=4, quant="w8a8", graph_capture="full", layers=4), DecodeRequest(bs=4, ctx=1024), evaluate=True)
    assert c_acl.span_ns <= c_eager.span_ns


@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(("cid", "mid", "spec_k", "spec_acc"), (
    ("glm-5.1-k3", "glm-5.1", 3, 2.0),
    ("glm-5.1-k7", "glm-5.1", 7, 4.0),
    ("glm-5.2-k7", "glm-5.2", 7, 4.0),
    ("glm-5.3-k7", "glm-5.3", 7, 4.0),
), ids=lambda x: x if isinstance(x, str) else "")
def test_a3_spec_decode_lower_bound_conservation(cid: str, mid: str, spec_k: int, spec_acc: float) -> None:
    spec = build_spec(
        mid, SKU_A3_9362, dp=1, tp=4, ep=4, quant="bf16",
        spec_method="mtp", proposal_tokens=spec_k, acceptance_length=spec_acc, layers=4,
    )
    _compiled, receipt, report = evaluate_clean_modeling(
        spec,
        VerifyRequest(bs=4, ctx=1024, proposal_tokens=spec_k, accepted_tokens=int(spec_acc)),
    )
    assert_conserved_report(receipt, report)
