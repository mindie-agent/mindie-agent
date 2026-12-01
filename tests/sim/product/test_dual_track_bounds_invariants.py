# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dual-track bounds, forward fusion witness firewall, and discrete hardware gate ratchets.

[Role] Enforce one-way forward witness boundaries, cross-AIC private L1 routing
  legality, parallel non-critical branch wall-clock conservation, dynamic
  ``ResidentMemoryReceipt`` recomputation / OOM rejection, and zero-clamping
  Theorems 1 & 2 across Dense/GQA models.
[Invariants] Zero mocks, zero clamping, zero host pollution, and zero SKU/process
  literals outside ``tests/_support/axes.py``.
[Timeouts & Locks] Deterministic CPU-only evaluation; no locks, network, or NPU
  device contexts.
[Side-Effect Policy] Pure in-memory evaluation; writes nothing to disk.
"""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from _support.axes import BODY_DEFAULT_SKUS, GEN2_SKU, GEN3_SKU, GEN5_DT_SKU
from mindie_agent.sim import api
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry, default_abi_registry, default_sku_for_arch
from mindie_agent.sim.optimization.abi_attribution import (
    WitnessAttributionStep,
    attribute_witness_gains,
    classify_abi_query,
    compute_unmapped_global_residual_ns,
    verify_attribution_conservation,
)
from mindie_agent.sim.optimization.fusion_witness import (
    FORWARD_WITNESS_FAMILIES,
    WITNESS_FAMILY_ATTENTION_MLA_SPARSE,
    WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,
    WITNESS_FAMILY_MOE_BLOCK,
    WITNESS_FAMILY_NORM_QUANT_EPILOGUE,
    WITNESS_FAMILY_SIBLING_PROJECTION,
    FlashMlaScoreSlotCheck,
    LinearAttnWyStateCheck,
    WitnessCandidate,
    check_grouped_gemm_tail_split_legality,
    evaluate_forward_witnesses,
    generate_forward_witness_candidates,
    recompute_witness_memory_receipt,
    validate_flash_mla_score_slot_sync,
    validate_fuse_region_hardware_legality,
    validate_linear_attn_wy_and_state_equivalence,
    validate_megamoe_hardware_contract,
)
from mindie_agent.sim.optimization.ladder import solve_five_level_ladder
from mindie_agent.sim.prediction.capacity import ResidentGrantEntry
from mindie_agent.sim.prediction.operators.grouped_moe.quant_grouped_schedule import (
    QuantGroupedTiling,
    plan_quant_grouped,
)
from mindie_agent.sim.prediction.operators.linear_attention.common import compute_wy_chunk_work
from mindie_agent.sim.prediction.operators.paged_mla.common import FIA_ABI, FLASH_ABI
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    FLASH_HEAD_TILE,
    FLASH_KEY_TILE,
    Spec as PagedMlaSpec,
    _job_pipeline as paged_mla_job_pipeline,
)
from mindie_agent.sim.prediction.program.stages import Stage
from mindie_agent.sim.prediction.results import StepRequest
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource
from mindie_agent.sim.prediction.runtime.exposed_observer import (
    ObservedInterval,
    attribute_stream0_intervals,
)
from mindie_agent.sim.prediction.runtime.tile_solver import LiveBufferSpec, TileShape
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.rewrite.oracle import ScenarioRequest, _baseline, prepare_scenario
from mindie_agent.sim.rewrite.schema import FuseRegion, SelectTemplate
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.operators import KernelBinding, OpSpec
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary, EngineeringAttributionRecord
from mindie_agent.sim.schema.subgraphs import SemanticRegion, StateSlotRef
from mindie_agent.sim.templates.contracts import (
    CatlassKernelSpec,
    DslKernelSpec,
    EdgeRouteBinding,
    FuseRegionSpec,
    SemanticWorkItem,
    TensorRangeObligation,
)
from mindie_agent.sim.templates.dsl_catalog import (
    COMMIT_KDA,
    FLASH_KDA,
    MEGA_KDA,
    MLA_PROLOG,
    MQSMLA,
    QSLI,
    CommitRecurrentKdaProblem,
    FlashKdaProblem,
    MegaRecurrentKdaProblem,
    MixedQuantSparseMlaProblem,
    MlaPrologProblem,
    QsliProblem,
)
from mindie_agent.sim.templates.fuse_region import compile_fuse_region

pytestmark = pytest.mark.tier1

REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_SRC_ROOT = REPO_ROOT / "src" if (REPO_ROOT / "mindie_agent" / "sim").is_dir() else REPO_ROOT
FUSION_WITNESS_PATH = SIM_SRC_ROOT / "mindie_sim" / "optimization" / "fusion_witness.py"
NS_PER_MS = 1_000_000
PREFILL_TOKENS = 128
OUTPUT_TOKENS = 16
LAYER_COUNT = 1
TP_SHARD = 4
CRIT_BRANCH_MS = 6.0
SIDE_BRANCH_BEFORE_MS = 4.0
SIDE_BRANCH_AFTER_MS = 2.0
TEST_WORKSPACE_BYTES = 64 * 1024 * 1024
OOM_EXTRA_BYTES = 1024 * 1024
EDGE_TEST_BYTES = 4096
MOE_SINGLE_LAYER = 1
MOE_LAYER_COUNT = 2
MOE_EP_SHARD = 8
MOE_FAST_EP_SHARD = 2
MOE_PREFILL_TOKENS = 32
MOE_EXPERTS_DIVISIBLE = 512
MOE_EXPERTS_INDIVISIBLE = 10
MOE_EP_DIVISOR_FAIL = 4
MOE_HIDDEN_VALID = 2560
MOE_HIDDEN_NON_512 = 1280
MOE_HIDDEN_UNALIGNED = 2500
MOE_INTER_VALID = 640
MOE_LOCAL_EXPERTS_PER_RANK = 64
MOE_TOPK = 8
MOE_TINY_SRAM_BYTES = 1024
TAIL_HIST_TRAILING_ZERO = (16, 8, 0)
TAIL_HIST_NO_TRAILING_ZERO = (16, 8)
TAIL_HIST_MIDDLE_ZERO = (16, 0, 8)
TAIL_MATRIX_N = 1024
TAIL_MATRIX_K = 128
TAIL_BASE_M = 16
TAIL_BASE_N = 256
TAIL_BASE_K = 128
TAIL_USED_CORES = 6
LADDER_MAX_TRIALS = 2
MOE_ALLTOALL_FAMILIES = frozenset({"alltoall", "alltoallv"})
ATTN_SINGLE_LAYER = 1
ATTN_TP_SHARD = 2
ATTN_DECODE_CONTEXT = 512
ATTN_PREFILL_TOKENS = 32
ATTN_FLASH_HEADS = 64
ATTN_FLASH_PAGE_SIZE = 128
ATTN_FLASH_TILE_COUNT = 3
ATTN_FLASH_HIDDEN_DIM = 7168
ATTN_FLASH_Q_LORA = 1536
ATTN_FLASH_KVR = 576
ATTN_FLASH_NOPE = 128
ATTN_FLASH_ROPE = 64
ATTN_QSLI_CANDIDATES = 1024
ATTN_QSLI_TOPK = 256
ATTN_MQS_ORI = 256
ATTN_MQS_CMP = 256
ATTN_SINGLE_SCORE_SLOT = 1
ATTN_DOUBLE_SCORE_SLOT = 2
LIN_ALL_FAMILY_COUNT = 5
LIN_HEAD_DIM = 128
LIN_GDN_KEY_HEADS = 8
LIN_GDN_VAL_HEADS = 24
LIN_KDA_HEADS = 24
LIN_MEGA_HEADS = 96
LIN_MEGA_HIDDEN = 7168
LIN_MEGA_TP = 4
LIN_MEGA_SEQ = 4
LIN_SPEC_Q = 8
LIN_SPEC_PAIRS = 28
LIN_CHUNK_TOKENS = 64
LIN_CHUNK_PAIRS = 2016
LIN_OVERFLOW_TILE = 256
LIN_DOUBLE_COPIES = 2
LIN_ROLLBACK_DEPTH_SMALL = 1
LIN_ROLLBACK_DEPTH_LARGE = 4
LIN_COMMIT_ACCEPTED = (3, 2)

_BANNED_WITNESS_IMPORT_TOKENS = (
    "abi_registry",
    "ProbedAbiRegistry",
    "default_abi_registry",
    "rewrite.algebra",
)


def _witness_hw(target) -> dict[str, object]:
    dp = target if isinstance(target, DatapathCapabilitySpec) else datapath_for_die(target.handle.scenario.case.machine.dies[0])
    return {"datapath": dp, "aic_budget": dp.aic_count, "aiv_budget": dp.aiv_count}


def _compose_dense_gqa_case(
    sku: str, *, quant: str = "bf16", tp: int = TP_SHARD, raw_eager: bool = False,
):
    options = {
        "layers": LAYER_COUNT,
        "tp": tp,
        "dp": 1,
        "ep": 1,
        "pp": 1,
        "num_devices": tp,
        "quant": quant,
        "prompt_tokens": PREFILL_TOKENS,
        "output_tokens": OUTPUT_TOKENS,
        "concurrency": 1,
    }
    if raw_eager:
        options["raw_eager"] = True
    return api.compose_case("qwen3-32b", sku, options=options)


def test_fusion_witness_firewall_forbids_abi_registry_and_recipe_matching() -> None:
    """AST firewall ratchet: zero abi_registry/algebra imports and zero .recipe matching."""
    source = FUSION_WITNESS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(FUSION_WITNESS_PATH))
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in _BANNED_WITNESS_IMPORT_TOKENS):
                    violations.append(f"L{node.lineno}:import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "")
            if any(tok in mod for tok in _BANNED_WITNESS_IMPORT_TOKENS):
                violations.append(f"L{node.lineno}:from_import:{mod}")
            for alias in node.names:
                if any(tok in alias.name for tok in _BANNED_WITNESS_IMPORT_TOKENS):
                    violations.append(f"L{node.lineno}:from_symbol:{mod}.{alias.name}")
        elif isinstance(node, ast.Call):
            callee = (
                node.func.id if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            )
            if callee in {"import_module", "__import__"}:
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if any(tok in arg.value for tok in _BANNED_WITNESS_IMPORT_TOKENS):
                            violations.append(f"L{node.lineno}:dynamic_import:{arg.value}")
            elif callee == "min":
                for arg in (*node.args, *(kw.value for kw in node.keywords)):
                    for sub in ast.walk(arg):
                        tok = sub.id if isinstance(sub, ast.Name) else (sub.attr if isinstance(sub, ast.Attribute) else "")
                        if "ub_wall" in tok:
                            violations.append(f"L{node.lineno}:ub_wall_clamping_cheat:{tok}")
        elif isinstance(node, ast.Attribute) and node.attr == "recipe":
            violations.append(f"L{node.lineno}:recipe_attribute_access")

    assert not violations, f"fusion_witness firewall violations: {violations}"


@pytest.mark.parametrize("sku", BODY_DEFAULT_SKUS)
def test_cross_aic_private_l1_route_and_pool_owner_rejected(sku: str) -> None:
    """Gate 1: cross-AIC l0c->l1, cross-AIC l1->l1, and pool/owner mismatches fail closed."""
    case = _compose_dense_gqa_case(sku)
    dp = datapath_for_die(case.machine.dies[0])
    assert dp.aic_count >= 2

    cross_aic_edge = EdgeRouteBinding(
        src_op="gemm_producer",
        producer_version=0,
        view_id="acc_to_l1",
        dst_op="gemm_consumer",
        iter_kind="tile_pipelined",
        route_kind="l0c->l1",
        src_owner_axis="aic",
        dst_owner_axis="aic",
        representation="fp32",
        layout="contiguous",
        ring_depth=1,
    )
    deps = {"gemm_producer": (), "gemm_consumer": ("gemm_producer",)}
    stages = {"gemm_producer": Stage("gemm_producer"), "gemm_consumer": Stage("gemm_consumer")}
    edge_bytes = {"acc_to_l1": EDGE_TEST_BYTES}
    edge_owners = {"acc_to_l1": (0, 1)}

    spec, lowering, rej = validate_fuse_region_hardware_legality(
        "cross_aic_l0c_l1",
        ("gemm_producer", "gemm_consumer"),
        dp,
        dependencies=deps,
        op_stages=stages,
        edge_routes=(cross_aic_edge,),
        edge_bytes=edge_bytes,
        edge_owners=edge_owners,
    )
    assert spec is None and lowering is None
    assert rej is not None
    assert rej.reason == "fuse_region_private_l1_unreachable"

    with pytest.raises(ModelingError, match="fuse_region_private_l1_unreachable"):
        compile_fuse_region(
            "cross_aic_l0c_l1_direct",
            ("gemm_producer", "gemm_consumer"),
            dp,
            dependencies=deps,
            op_stages=stages,
            edge_routes=(cross_aic_edge,),
            edge_bytes=edge_bytes,
            edge_owners=edge_owners,
        )

    # Cross-AIC private l1->l1 routing must also be rejected deterministically.
    l1_spec, l1_low, l1_rej = validate_fuse_region_hardware_legality(
        "cross_aic_l1_l1",
        ("gemm_producer", "gemm_consumer"),
        dp,
        dependencies=deps,
        op_stages=stages,
        edge_routes=(),
        edge_bytes={},
        extra_route_checks=(("l1", "l1", "bf16", (0, 1), "private_l1_peer"),),
    )
    assert l1_spec is None and l1_low is None
    assert l1_rej is not None
    assert l1_rej.reason == "fuse_region_private_l1_unreachable"

    # LiveBufferSpec pool/owner mismatches must fail closed in TileSolver.
    with pytest.raises(ModelingError, match="live_buffer_pool_owner_mismatch"):
        LiveBufferSpec("bad_ub_owner", "ub", EDGE_TEST_BYTES, 0, 1, owner_kind="aic")
    with pytest.raises(ModelingError, match="live_buffer_pool_owner_mismatch"):
        LiveBufferSpec("bad_l1_owner", "l1", EDGE_TEST_BYTES, 0, 1, owner_kind="aiv")


def _run_two_stream_parallel_engine(crit_ms: float, side_ms: float) -> tuple[int, dict[str, int], int]:
    """Execute two parallel Engine streams and attribute conserved Stream-0 exposure."""
    engine = Engine(
        [
            Resource("stream_crit", 1.0, "ms", "fair", 1),
            Resource("stream_side", 1.0, "ms", "fair", 1),
        ],
        backend="python",
    )
    start = engine.submit("start")
    crit_done = engine.submit("crit", after=(start,), work={"stream_crit": crit_ms})
    side_done = engine.submit("side", after=(start,), work={"stream_side": side_ms})
    join_done = engine.submit("join", after=(crit_done, side_done))
    engine.advance(until=(join_done,))

    terminal_ns = round(float(join_done.time) * NS_PER_MS)
    crit_end_ns = round(float(crit_done.time) * NS_PER_MS)
    side_end_ns = round(float(side_done.time) * NS_PER_MS)
    exposure = attribute_stream0_intervals(
        (
            ObservedInterval("crit", "main", 0, 0, crit_end_ns, ordinal=0, label="crit", replica=0),
            ObservedInterval("side", "aux", 1, 0, side_end_ns, ordinal=1, label="side", replica=0),
        ),
        start_ns=0,
        terminal_ns=terminal_ns,
    )
    return terminal_ns, dict(exposure.exposed_ns_by_op), int(exposure.idle_or_wait_ns)


def test_parallel_non_critical_branch_books_zero_wall_saving() -> None:
    """Speeding up masked parallel 4ms branch to 2ms under 6ms critical branch books 0 ns."""
    t_sim_ns, before_exposed, before_idle = _run_two_stream_parallel_engine(
        CRIT_BRANCH_MS, SIDE_BRANCH_BEFORE_MS,
    )
    u_fused_ns, after_exposed, after_idle = _run_two_stream_parallel_engine(
        CRIT_BRANCH_MS, SIDE_BRANCH_AFTER_MS,
    )
    expected_ns = round(CRIT_BRANCH_MS * NS_PER_MS)

    assert t_sim_ns == expected_ns
    assert u_fused_ns == expected_ns
    assert t_sim_ns - u_fused_ns == 0
    assert sum(before_exposed.values()) + before_idle == expected_ns
    assert sum(after_exposed.values()) + after_idle == expected_ns
    assert after_exposed.get("crit", 0) == expected_ns
    assert after_exposed.get("side", 0) == 0


def test_dynamic_resident_memory_receipt_recomputes_and_rejects_oom() -> None:
    """Gate 4: workspace change yields distinct allocation_digest; OOM candidate is rejected."""
    case = _compose_dense_gqa_case(GEN5_DT_SKU, quant="bf16")
    req = StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="body")
    pt = load_primitives(GEN5_DT_SKU)
    dossier = prepare_scenario(
        ScenarioRequest(case, req, "vllm-ascend", primitive_table=pt),
        primitive_table=pt,
    )

    base_res = evaluate_forward_witnesses(dossier, (), primitive_table=pt)
    base_digest = base_res.memory_receipt.allocation_digest
    assert base_digest
    usable_hbm = min(die.usable_hbm_bytes for die in base_res.memory_receipt.dies)
    assert usable_hbm > 0

    # A candidate with an explicit modest workspace must recompute a distinct allocation_digest.
    from mindie_agent.sim.optimization.fusion_witness import recompute_witness_memory_receipt

    ws_receipt, ws_rej = recompute_witness_memory_receipt(
        case,
        req,
        plan=base_res.best_plan,
        applied=base_res.best_eval.applied,
        region_summaries=base_res.best_eval.region_summaries,
        step_eval=base_res.best_eval.step_eval,
        extra_workspace_bytes=TEST_WORKSPACE_BYTES,
        candidate_id="modest_workspace",
    )
    assert ws_rej is None
    assert ws_receipt.allocation_digest != base_digest
    assert ws_receipt.peak_die_hbm_bytes >= base_res.memory_receipt.peak_die_hbm_bytes + TEST_WORKSPACE_BYTES

    # An OOM workspace candidate must be deterministically rejected by evaluate_forward_witnesses.
    oom_bytes = usable_hbm + OOM_EXTRA_BYTES
    oom_cand = WitnessCandidate(
        candidate_id="oom_workspace_witness",
        family=WITNESS_FAMILY_SIBLING_PROJECTION,
        region_ids=("synthetic:oom",),
        operations=(),
        plan=dossier.mainline_plan,
        extra_hbm_workspace_bytes=oom_bytes,
        placed_hbm_workspaces=(
            ResidentGrantEntry(
                grant_id="oom_workspace_witness:r0.s0.d0",
                category="rewrite_workspace",
                physical_backing_id="oom_workspace_witness:r0.s0.d0",
                tier="hbm",
                runtime_bytes=oom_bytes,
                allocated_bytes=oom_bytes,
                valid_bytes=oom_bytes,
                lifetime="witness:oom_workspace_witness",
                replica=0,
                stage=0,
                rank=0,
                die_id=0,
            ),
        ),
    )
    oom_res = evaluate_forward_witnesses(dossier, (oom_cand,), primitive_table=pt)
    assert oom_res.winning_candidate is None
    assert oom_res.best_wall_ns == oom_res.identity_wall_ns
    assert any(rej.reason == "resident_memory_oom" and rej.candidate_id == "oom_workspace_witness" for rej in oom_res.rejections)


@pytest.mark.parametrize("sku", BODY_DEFAULT_SKUS)
def test_forward_sibling_and_norm_quant_dual_track_bounds_zero_clamping(sku: str) -> None:
    """End-to-end Family 1 & 2 forward witness + Theorems 1 & 2 with zero clamping."""
    pt = load_primitives(sku)
    req = StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="body")

    # 1. BF16 Dense/GQA: forward sibling projection merge + K2 CATLASS + Theorems 1 & 2.
    bf16_case = _compose_dense_gqa_case(sku, quant="bf16")
    bf16_report = solve_five_level_ladder(bf16_case, req, primitive_table=pt, max_trials=6)
    assert bf16_report.dual_certificate.bound_scope == "current_op"
    assert bf16_report.global_dual_certificate is not None
    assert bf16_report.global_dual_certificate.bound_scope == "global_pre_lowering"
    assert bf16_report.dual_track_bounds is not None

    dt_bf16 = bf16_report.dual_track_bounds
    assert 0 < dt_bf16.l_global_ns <= dt_bf16.l_cur_ship_ns <= dt_bf16.u_cur_ns <= dt_bf16.t_sim_ns
    assert 0 < dt_bf16.l_global_ns <= dt_bf16.l_cur_fused_ns <= dt_bf16.u_fused_ns <= dt_bf16.u_cur_ns <= dt_bf16.t_sim_ns
    assert bf16_report.ladder.l_global_ns == bf16_report.global_dual_certificate.l_star_lean_ns

    bf16_dossier = prepare_scenario(
        ScenarioRequest(bf16_case, req, "vllm-ascend", primitive_table=pt),
        primitive_table=pt,
    )
    sib_cands, _ = generate_forward_witness_candidates(
        bf16_dossier,
        **_witness_hw(bf16_dossier),
        families=(WITNESS_FAMILY_SIBLING_PROJECTION,),
    )
    assert sib_cands, "expected non-empty forward sibling projection candidates from SemanticRegions"
    assert any(isinstance(c.catlass_spec, CatlassKernelSpec) for c in sib_cands)

    fw_bf16 = evaluate_forward_witnesses(bf16_dossier, sib_cands[:2], primitive_table=pt)
    assert fw_bf16.best_wall_ns <= fw_bf16.identity_wall_ns
    assert fw_bf16.memory_receipt.allocation_digest
    assert sum(dur for _, dur in fw_bf16.exposed_intervals) == fw_bf16.best_wall_ns

    # Multi-op sibling projections (GDN QKVZ + BA -> QKVZBA) must produce sibling_merge witnesses.
    qkvzba_case = api.compose_case(
        "qwen3.5-27b",
        sku,
        options={
            "layers": LAYER_COUNT,
            "tp": TP_SHARD,
            "dp": 1,
            "ep": 1,
            "pp": 1,
            "num_devices": TP_SHARD,
            "quant": "bf16",
            "prompt_tokens": PREFILL_TOKENS,
            "output_tokens": OUTPUT_TOKENS,
            "concurrency": 1,
        },
    )
    qkvzba_dossier = prepare_scenario(
        ScenarioRequest(qkvzba_case, req, "vllm-ascend", primitive_table=pt),
        primitive_table=pt,
    )
    qkvzba_cands, _ = generate_forward_witness_candidates(
        qkvzba_dossier,
        **_witness_hw(qkvzba_dossier),
        families=(WITNESS_FAMILY_SIBLING_PROJECTION,),
    )
    merge_cands = [c for c in qkvzba_cands if c.candidate_id.startswith("sibling_merge:")]
    assert merge_cands, "expected multi-op sibling_merge witness on QKVZ+BA sibling_group_key"
    fw_merge = evaluate_forward_witnesses(qkvzba_dossier, merge_cands[:2], primitive_table=pt)
    assert fw_merge.best_wall_ns <= fw_merge.identity_wall_ns
    assert fw_merge.accepted_candidates, "expected at least one sibling_merge witness accepted on Engine"

    # 2. Quantized Dense/GQA (w8a8): forward Norm+Quant UB epilogue + Theorems 1 & 2.
    w8a8_case = _compose_dense_gqa_case(sku, quant="w8a8")
    w8a8_report = solve_five_level_ladder(w8a8_case, req, primitive_table=pt, max_trials=6)
    assert w8a8_report.dual_certificate.bound_scope == "current_op"
    assert w8a8_report.global_dual_certificate is not None
    assert w8a8_report.global_dual_certificate.bound_scope == "global_pre_lowering"
    assert w8a8_report.dual_track_bounds is not None

    dt_q = w8a8_report.dual_track_bounds
    assert 0 < dt_q.l_global_ns <= dt_q.l_cur_ship_ns <= dt_q.u_cur_ns <= dt_q.t_sim_ns
    assert 0 < dt_q.l_global_ns <= dt_q.l_cur_fused_ns <= dt_q.u_fused_ns <= dt_q.u_cur_ns <= dt_q.t_sim_ns

    # Unfused raw-eager w8a8 preserves explicit norm -> quantize and residual -> norm -> quantize
    # DAG edges so Family 2 compiles UB epilogue FuseRegionSpecs and accepts them on Engine.
    eager_w8a8_case = _compose_dense_gqa_case(sku, quant="w8a8", raw_eager=True)
    w8a8_dossier = prepare_scenario(
        ScenarioRequest(eager_w8a8_case, req, "raw-eager", primitive_table=pt),
        primitive_table=pt,
    )
    norm_cands, _ = generate_forward_witness_candidates(
        w8a8_dossier,
        **_witness_hw(w8a8_dossier),
        families=(WITNESS_FAMILY_NORM_QUANT_EPILOGUE,),
    )
    assert norm_cands, "expected non-empty forward Norm+Quant epilogue candidates from SemanticRegions"
    assert all(isinstance(c.fuse_spec, FuseRegionSpec) for c in norm_cands)
    assert all(0 < c.ub_peak_bytes <= c.ub_wall_bytes for c in norm_cands)
    fw_q = evaluate_forward_witnesses(
        w8a8_dossier, norm_cands[:2], primitive_table=pt,
    )
    assert fw_q.best_wall_ns <= fw_q.identity_wall_ns
    assert fw_q.accepted_candidates, "expected at least one forward Norm+Quant witness accepted on Engine"


def _compose_moe_case(
    model_id: str,
    sku: str,
    *,
    quant: str = "bf16",
    ep: int = MOE_EP_SHARD,
    layers: int = MOE_LAYER_COUNT,
    prompt_tokens: int = MOE_PREFILL_TOKENS,
    raw_eager: bool = False,
):
    options = {
        "layers": layers,
        "tp": 1,
        "dp": ep,
        "ep": ep,
        "pp": 1,
        "num_devices": ep,
        "quant": quant,
        "prompt_tokens": prompt_tokens,
        "output_tokens": OUTPUT_TOKENS,
        "concurrency": 1,
    }
    if raw_eager:
        options["raw_eager"] = True
    return api.compose_case(model_id, sku, options=options)


def test_grouped_gemm_trailing_empty_expert_disables_tail_split() -> None:
    """Gate 2: [16, 8, 0] disables tail splitting on preceding nonempty expert 8; [16, 8] permits it."""
    tiling = QuantGroupedTiling(
        base_m=TAIL_BASE_M,
        base_n=TAIL_BASE_N,
        base_k=TAIL_BASE_K,
        used_cores=TAIL_USED_CORES,
    )

    trailing_legality = check_grouped_gemm_tail_split_legality(
        TAIL_HIST_TRAILING_ZERO, n=TAIL_MATRIX_N, k=TAIL_MATRIX_K, tiling=tiling,
    )
    assert trailing_legality.preserved_histogram == TAIL_HIST_TRAILING_ZERO
    assert trailing_legality.group_count == len(TAIL_HIST_TRAILING_ZERO)
    assert trailing_legality.last_group_index == len(TAIL_HIST_TRAILING_ZERO) - 1
    assert trailing_legality.last_nonempty_group_index == 1
    assert trailing_legality.trailing_empty_groups == 1
    assert trailing_legality.tail_split_permitted is False
    assert trailing_legality.reason == "trailing_empty_expert_disables_tail_split"
    assert trailing_legality.zero_groups_skip_owner_rotation is True
    assert trailing_legality.schedule_last_group_splits is False

    clean_legality = check_grouped_gemm_tail_split_legality(
        TAIL_HIST_NO_TRAILING_ZERO, n=TAIL_MATRIX_N, k=TAIL_MATRIX_K, tiling=tiling,
    )
    assert clean_legality.preserved_histogram == TAIL_HIST_NO_TRAILING_ZERO
    assert clean_legality.group_count == len(TAIL_HIST_NO_TRAILING_ZERO)
    assert clean_legality.last_group_index == 1
    assert clean_legality.last_nonempty_group_index == 1
    assert clean_legality.trailing_empty_groups == 0
    assert clean_legality.tail_split_permitted is True
    assert clean_legality.reason == "original_last_group_tail_split_permitted"
    assert clean_legality.schedule_last_group_splits is True

    # Cross-check zero-row middle expert: offsets advance without rotating start owner,
    # and the original last group (index 2) remains eligible for final-round tail splitting.
    middle_zero_legality = check_grouped_gemm_tail_split_legality(
        TAIL_HIST_MIDDLE_ZERO, n=TAIL_MATRIX_N, k=TAIL_MATRIX_K, tiling=tiling,
    )
    assert middle_zero_legality.preserved_histogram == TAIL_HIST_MIDDLE_ZERO
    assert middle_zero_legality.tail_split_permitted is True
    assert middle_zero_legality.schedule_last_group_splits is True
    sched_clean = plan_quant_grouped(TAIL_HIST_NO_TRAILING_ZERO, n=TAIL_MATRIX_N, k=TAIL_MATRIX_K, tiling=tiling)
    sched_mid = plan_quant_grouped(TAIL_HIST_MIDDLE_ZERO, n=TAIL_MATRIX_N, k=TAIL_MATRIX_K, tiling=tiling)
    assert sched_clean.summary()["geometry"]["last_group_splits"] is True
    assert sched_mid.summary()["geometry"]["last_group_splits"] is True
    assert sched_mid.summary()["geometry"]["groups"] == len(TAIL_HIST_MIDDLE_ZERO)


def test_megamoe_hardware_contract_rejections_and_explicit_alltoall_preservation() -> None:
    """Gate 3: illegal MegaMoE contracts fail closed and Path B preserves explicit AllToAll + moe_weighted_unpermute."""
    gen2_case = _compose_moe_case(
        "qwen3.8-flash-next", GEN2_SKU, quant="w8a8", ep=MOE_FAST_EP_SHARD, layers=MOE_SINGLE_LAYER, raw_eager=True,
    )
    gen3_case = _compose_moe_case("qwen3.8-flash-next", GEN3_SKU, quant="bf16", ep=MOE_FAST_EP_SHARD, layers=MOE_SINGLE_LAYER)
    gen5_case = _compose_moe_case("qwen3.8-flash-next", GEN5_DT_SKU, quant="bf16", ep=MOE_FAST_EP_SHARD, layers=MOE_SINGLE_LAYER)

    dp_gen2 = datapath_for_die(gen2_case.machine.dies[0])
    dp_gen3 = datapath_for_die(gen3_case.machine.dies[0])
    dp_gen5 = datapath_for_die(gen5_case.machine.dies[0])

    # 1. Interface A (pure hardware physics): Gen2, Arch35 without l0c->ub, SRAM overflow,
    #    E % ep != 0, and invalid activation fail closed.
    ok_gen2, reason_gen2 = validate_megamoe_hardware_contract(
        dp_gen2, arch_family=gen2_case.machine.arch_family, ep_world_size=MOE_EP_SHARD,
        num_experts=MOE_EXPERTS_DIVISIBLE, hidden_dim=MOE_HIDDEN_VALID, activation="swiglu",
        aic_budget=dp_gen2.aic_count, aiv_budget=dp_gen2.aiv_count,
    )
    assert ok_gen2 is False and reason_gen2 == "megamoe_unsupported_on_a2"

    dp_gen5_no_l0c_ub = replace(
        dp_gen5, usable_paths=tuple(p for p in dp_gen5.usable_paths if not (p.source == "l0c" and p.target == "ub")),
    )
    ok_no_route, reason_no_route = validate_megamoe_hardware_contract(
        dp_gen5_no_l0c_ub, arch_family=gen5_case.machine.arch_family, ep_world_size=MOE_EP_SHARD,
        num_experts=MOE_EXPERTS_DIVISIBLE, hidden_dim=MOE_HIDDEN_VALID, activation="swiglu",
        aic_budget=dp_gen5_no_l0c_ub.aic_count, aiv_budget=dp_gen5_no_l0c_ub.aiv_count,
    )
    assert ok_no_route is False and reason_no_route == "megamoe_arch35_requires_l0c_to_ub"

    ok_sram_ovf, reason_sram_ovf = validate_megamoe_hardware_contract(
        dp_gen5, arch_family=gen5_case.machine.arch_family, ep_world_size=MOE_EP_SHARD,
        num_experts=MOE_EXPERTS_DIVISIBLE, hidden_dim=MOE_HIDDEN_VALID, activation="swiglu",
        available_sram_bytes=MOE_TINY_SRAM_BYTES,
        aic_budget=dp_gen5.aic_count, aiv_budget=dp_gen5.aiv_count,
    )
    assert ok_sram_ovf is False and reason_sram_ovf in {"sram_capacity_overflow", "ub_capacity_overflow"}

    ok_bad_div, reason_bad_div = validate_megamoe_hardware_contract(
        dp_gen5, arch_family=gen5_case.machine.arch_family, ep_world_size=MOE_EP_DIVISOR_FAIL,
        num_experts=MOE_EXPERTS_INDIVISIBLE, hidden_dim=MOE_HIDDEN_VALID, activation="swiglu",
        aic_budget=dp_gen5.aic_count, aiv_budget=dp_gen5.aiv_count,
    )
    assert ok_bad_div is False and reason_bad_div == "megamoe_num_experts_not_divisible_by_ep"

    ok_bad_act, reason_bad_act = validate_megamoe_hardware_contract(
        dp_gen5, arch_family=gen5_case.machine.arch_family, ep_world_size=MOE_EP_SHARD,
        num_experts=MOE_EXPERTS_DIVISIBLE, hidden_dim=MOE_HIDDEN_VALID, activation="invalid_act",
        aic_budget=dp_gen5.aic_count, aiv_budget=dp_gen5.aiv_count,
    )
    assert ok_bad_act is False and reason_bad_act == "megamoe_activation_unknown"

    # 2. Interface A admits physically feasible Gen3 and Gen5 candidates even with non-512/64-aligned hidden dim.
    for dp_ok, fam_ok, h_ok in (
        (dp_gen3, gen3_case.machine.arch_family, MOE_HIDDEN_VALID),
        (dp_gen5, gen5_case.machine.arch_family, MOE_HIDDEN_NON_512),
        (dp_gen5, gen5_case.machine.arch_family, MOE_HIDDEN_UNALIGNED),
    ):
        ok_phys, _ = validate_megamoe_hardware_contract(
            dp_ok, arch_family=fam_ok, ep_world_size=MOE_EP_SHARD,
            num_experts=MOE_EXPERTS_DIVISIBLE, hidden_dim=h_ok, activation="swiglu",
            aic_budget=dp_ok.aic_count, aiv_budget=dp_ok.aiv_count,
        )
        assert ok_phys is True

    # 3. Interface B (L1 ProbedAbiRegistry + abi_attribution): classifies physically feasible
    #    non-aligned A5 MegaMoE candidate honestly as ``extend_abi``.
    reg = default_abi_registry()
    ver, sku_a5 = reg.get_snapshot("A5").stack_or_cann_version, default_sku_for_arch("A5")
    megamoe_unaligned_q = AbiQueryKey(
        soc_arch="A5", sku_id=sku_a5, abi_id="aclnnMegaMoe", graph_motif="moe_mc2_frame",
        model_scope="target", draft_quant_mode="none", pr_track="shipping",
        operands=(
            OperandPortSig("context", "int32", "ND", False, (1,), "none", (), "none", ()),
            OperandPortSig("x", "bf16", "ND", False, (MOE_PREFILL_TOKENS, MOE_HIDDEN_UNALIGNED), "dense", (), "none", ()),
            OperandPortSig("topk_ids", "int32", "ND", False, (MOE_PREFILL_TOKENS, MOE_TOPK), "none", (), "none", ()),
            OperandPortSig("topk_weights", "fp32", "ND", False, (MOE_PREFILL_TOKENS, MOE_TOPK), "dense", (), "none", ()),
            OperandPortSig("weight1", "bf16", "ND", False, (MOE_LOCAL_EXPERTS_PER_RANK, 2 * MOE_INTER_VALID, MOE_HIDDEN_UNALIGNED), "dense", (), "none", ()),
            OperandPortSig("weight2", "bf16", "ND", False, (MOE_LOCAL_EXPERTS_PER_RANK, MOE_HIDDEN_UNALIGNED, MOE_INTER_VALID), "dense", (), "none", ()),
        ),
        outputs=(
            OperandPortSig("y", "bf16", "ND", False, (MOE_PREFILL_TOKENS, MOE_HIDDEN_UNALIGNED), "dense", (), "none", ()),
            OperandPortSig("expert_token_nums", "int32", "ND", False, (MOE_LOCAL_EXPERTS_PER_RANK,), "none", (), "none", ()),
        ),
        rank_placement="ub_ccu_intramachine", world_size=MOE_EP_SHARD, comm_group_id="ep",
        comm_domain_width=MOE_EP_SHARD, comm_dtype="bf16", reduction_kind="none",
        activation_kind="swiglu", activation_params=(), has_bias=False, has_active_mask=False,
        dispatch_quant_mode=0, shared_experts_per_rank=0, top_k=MOE_TOPK, moe_expert_num=MOE_EXPERTS_DIVISIBLE,
        qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False, pcp_size=1,
        kv_cache_dtype="none", has_kpool_indexer=False, dcp_size=1, is_act_and_mul=False,
        enabled_stack_passes=frozenset(), stack_or_cann_version=ver,
    )
    abi_verdict = reg.verify(megamoe_unaligned_q)
    assert abi_verdict.status == "rejected_abi"
    cat, _, detail = classify_abi_query(megamoe_unaligned_q, abi_registry=reg, shipping_bindings=())
    assert cat == "extend_abi" and "rejected_shape_or_align:" in detail

    # 4. Path B explicit AllToAll + moe_weighted_unpermute preservation when MegaMoE is ineligible.
    req = StepRequest(phase="prefill", tokens=MOE_PREFILL_TOKENS, context=0, sequences=1, scope="body")
    pt_gen2 = load_primitives(GEN2_SKU)
    dossier = prepare_scenario(
        ScenarioRequest(gen2_case, req, "raw-eager", primitive_table=pt_gen2),
        primitive_table=pt_gen2,
    )
    moe_cands, moe_rejs = generate_forward_witness_candidates(
        dossier,
        **_witness_hw(dossier),
        families=(WITNESS_FAMILY_MOE_BLOCK,),
    )
    assert any(rej.reason == "megamoe_unsupported_on_a2" for rej in moe_rejs)
    assert not any(c.candidate_id.startswith("moe_megamoe:") for c in moe_cands)
    assert moe_cands, "expected Path B explicit-AllToAll MoE witness candidates when MegaMoE is rejected"

    base_ops = {op.op_id: op for entry in dossier.handle.scenario.atomic_ops for op in entry.ops}
    protected_ids = {
        op.op_id
        for op in base_ops.values()
        if op.family in MOE_ALLTOALL_FAMILIES
        or "moe_weighted_unpermute" in set(dict(op.metadata).get("semantic_effects") or ())
    }
    assert protected_ids, "expected explicit AllToAll and moe_weighted_unpermute ops in baseline MoE graph"
    for cand in moe_cands:
        for op_edit in cand.operations:
            if isinstance(op_edit, FuseRegion):
                member_ids = {ref.id for ref in op_edit.members}
                assert not (member_ids & protected_ids), f"Path B candidate touched protected comm/unpermute op: {cand.candidate_id}"
                for boundary in op_edit.kernel_boundaries:
                    assert boundary.abi_id not in {"aclnnMegaMoe", "mc2_combine"}

    fw_res = evaluate_forward_witnesses(dossier, moe_cands[:4], primitive_table=pt_gen2)
    assert fw_res.best_wall_ns <= fw_res.identity_wall_ns
    exec_ops = tuple(op for entry in fw_res.best_eval.applied.executable for op in entry.ops)
    assert any(op.family in MOE_ALLTOALL_FAMILIES for op in exec_ops)
    assert any("moe_weighted_unpermute" in set(dict(op.metadata).get("semantic_effects") or ()) for op in exec_ops)
    assert not any(dict(op.metadata).get("kernel_abi") == "mc2_combine" for op in exec_ops)


@pytest.mark.parametrize("sku", BODY_DEFAULT_SKUS)
@pytest.mark.parametrize("model_id", ("kimi-k3.1", "qwen3.8-flash-next"))
def test_forward_moe_dual_track_bounds_zero_clamping(sku: str, model_id: str) -> None:
    """End-to-end MoE dual-track Theorems 1 & 2 with zero clamping and forward SemanticRegion witnesses."""
    pt = load_primitives(sku)
    req = StepRequest(phase="prefill", tokens=MOE_PREFILL_TOKENS, context=0, sequences=1, scope="body")
    layers = MOE_LAYER_COUNT if model_id == "kimi-k3.1" else MOE_SINGLE_LAYER
    ladder_quant = "mxfp8" if sku == GEN5_DT_SKU else "bf16"
    eager_quant = "mxfp8" if sku == GEN5_DT_SKU else "w8a8"

    case = _compose_moe_case(model_id, sku, quant=ladder_quant, ep=MOE_FAST_EP_SHARD, layers=layers)
    report = solve_five_level_ladder(case, req, primitive_table=pt, max_trials=LADDER_MAX_TRIALS)
    assert report.dual_certificate.bound_scope == "current_op"
    assert report.global_dual_certificate is not None
    assert report.global_dual_certificate.bound_scope == "global_pre_lowering"
    assert report.dual_track_bounds is not None

    dt = report.dual_track_bounds
    assert 0 < dt.l_global_ns <= dt.l_cur_ship_ns <= dt.u_cur_ns <= dt.t_sim_ns
    assert 0 < dt.l_global_ns <= dt.l_cur_fused_ns <= dt.u_fused_ns <= dt.u_cur_ns <= dt.t_sim_ns
    assert report.ladder.l_global_ns == report.global_dual_certificate.l_star_lean_ns

    eager_case = _compose_moe_case(model_id, sku, quant=eager_quant, ep=MOE_FAST_EP_SHARD, layers=layers, raw_eager=True)
    dossier = prepare_scenario(
        ScenarioRequest(eager_case, req, "raw-eager", primitive_table=pt),
        primitive_table=pt,
    )
    baseline_scen = _baseline(dossier.handle, dossier.mainline_plan).scenario
    moe_region_ids = {
        reg.region_id
        for reg in getattr(baseline_scen, "semantic_regions", ())
        if reg.kind == "moe_block"
    }
    assert moe_region_ids, f"expected SemanticRegion(kind='moe_block') for {model_id}"

    moe_cands, _moe_rejs = generate_forward_witness_candidates(
        dossier,
        **_witness_hw(dossier),
        families=(WITNESS_FAMILY_MOE_BLOCK,),
    )
    assert moe_cands, f"expected forward moe_block witnesses directly from SemanticRegion on {model_id}"
    assert all(set(cand.region_ids).issubset(moe_region_ids) for cand in moe_cands)

    fw_res = evaluate_forward_witnesses(dossier, moe_cands[:4], primitive_table=pt)
    assert fw_res.best_wall_ns <= fw_res.identity_wall_ns
    assert fw_res.memory_receipt.allocation_digest
    assert sum(dur for _, dur in fw_res.exposed_intervals) == fw_res.best_wall_ns


def _compose_attention_case(
    model_id: str,
    sku: str,
    *,
    quant: str = "bf16",
    tp: int = ATTN_TP_SHARD,
    layers: int = ATTN_SINGLE_LAYER,
    prompt_tokens: int = ATTN_DECODE_CONTEXT,
    raw_eager: bool = False,
):
    options = {
        "layers": layers,
        "tp": tp,
        "dp": 1,
        "ep": 1,
        "pp": 1,
        "num_devices": tp,
        "quant": quant,
        "prompt_tokens": prompt_tokens,
        "output_tokens": OUTPUT_TOKENS,
        "concurrency": 1,
    }
    if raw_eager:
        options["raw_eager"] = True
    return api.compose_case(model_id, sku, options=options)


def test_flash_mla_single_score_slot_release0_sync_gate() -> None:
    """Pass 4.2b-1c1 Gate: FlashMLA enforces single UB score slot ``score_release0`` and rejects double-buffering."""
    ok_flash, reason_flash = validate_flash_mla_score_slot_sync(
        is_flash=True,
        score_slots=ATTN_SINGLE_SCORE_SLOT,
        release_stages=("score_release0",),
    )
    assert ok_flash and reason_flash == "flash_mla_single_slot_score_release0_verified"
    check_rec = FlashMlaScoreSlotCheck.evaluate(
        is_flash=True,
        score_slots=ATTN_SINGLE_SCORE_SLOT,
        release_stages=("score_release0",),
    )
    assert check_rec.passed and check_rec.score_slots == ATTN_SINGLE_SCORE_SLOT
    assert check_rec.release_stages == ("score_release0",)

    for bad_slots, bad_stages in (
        (ATTN_DOUBLE_SCORE_SLOT, ("score_release0", "score_release1")),
        (ATTN_DOUBLE_SCORE_SLOT, ("score_release0",)),
        (ATTN_SINGLE_SCORE_SLOT, ("score_release1",)),
        (ATTN_SINGLE_SCORE_SLOT, ("score_release0", "score_release1")),
        (ATTN_SINGLE_SCORE_SLOT, ()),
    ):
        ok_bad, reason_bad = validate_flash_mla_score_slot_sync(
            is_flash=True,
            score_slots=bad_slots,
            release_stages=bad_stages,
        )
        assert not ok_bad and reason_bad == "flash_mla_single_score_slot_required"

    ok_fia, reason_fia = validate_flash_mla_score_slot_sync(
        is_flash=False,
        score_slots=ATTN_DOUBLE_SCORE_SLOT,
        release_stages=("score_release0", "score_release1"),
    )
    assert ok_fia and reason_fia == "paged_mla_score_slot_sync_verified"

    def _dummy_stage(name, work, owner, *, heads, after=(), previous=()):
        del work, owner, heads
        return Stage(name, after=after, previous=previous)

    # Verify grounded paged_mla.py pipeline emits strictly score_release0 for FlashMLA
    # across both odd/even tile parities, and score_release0 + score_release1 for FIA.
    flash_spec = PagedMlaSpec(
        contexts=(ATTN_DECODE_CONTEXT,),
        heads=ATTN_FLASH_HEADS,
        kv_splits=1,
        page_size=ATTN_FLASH_PAGE_SIZE,
        native_abi=FLASH_ABI,
        key_tile=FLASH_KEY_TILE,
        head_tile=FLASH_HEAD_TILE,
    )
    flash_pipe = paged_mla_job_pipeline(
        0, (0, 0, ATTN_FLASH_TILE_COUNT, 1, ATTN_FLASH_HEADS), flash_spec, _dummy_stage,
    )
    flash_releases: set[str] = set()
    flash_score_waits: set[str] = set()
    for cycle_idx in range(ATTN_FLASH_TILE_COUNT):
        for st in flash_pipe.tile(cycle_idx):
            if st.name.startswith("score_release"):
                flash_releases.add(st.name)
            if st.name == "scores":
                flash_score_waits.update(st.previous)
    assert flash_releases == {"score_release0"}
    assert flash_score_waits == {"score_release0"}
    ok_pipe, _ = validate_flash_mla_score_slot_sync(
        is_flash=True,
        score_slots=len(flash_releases),
        release_stages=tuple(sorted(flash_releases)),
    )
    assert ok_pipe

    fia_spec = PagedMlaSpec(
        contexts=(ATTN_DECODE_CONTEXT,),
        heads=ATTN_FLASH_HEADS,
        kv_splits=1,
        page_size=ATTN_FLASH_PAGE_SIZE,
        native_abi=FIA_ABI,
    )
    fia_pipe = paged_mla_job_pipeline(
        0, (0, 0, ATTN_FLASH_TILE_COUNT, 1, ATTN_FLASH_HEADS), fia_spec, _dummy_stage,
    )
    fia_releases = {
        st.name
        for cycle_idx in range(ATTN_FLASH_TILE_COUNT)
        for st in fia_pipe.tile(cycle_idx)
        if st.name.startswith("score_release")
    }
    assert fia_releases == {"score_release0", "score_release1"}
    ok_fia_as_flash, rej_fia_as_flash = validate_flash_mla_score_slot_sync(
        is_flash=True,
        score_slots=len(fia_releases),
        release_stages=tuple(sorted(fia_releases)),
    )
    assert not ok_fia_as_flash and rej_fia_as_flash == "flash_mla_single_score_slot_required"

    # Forward witness generator deterministically rejects double-buffered FlashMLA candidates
    # and admits single-slot score_release0 FlashMLA candidates with sync provenance.
    def _make_attn_op(
        op_id: str,
        family: str,
        shape: tuple[int, ...],
        *,
        dtype: str,
        deps: tuple[str, ...] = (),
        mte2_bytes: float = 0.0,
        mte3_bytes: float = 0.0,
        hbm_bytes: float = 0.0,
        metadata: tuple[tuple[str, object], ...] = (),
    ) -> OpSpec:
        return OpSpec(
            op_id=op_id,
            family=family,
            phase="decode",
            stage=0,
            layer=0,
            requests=("r0",),
            semantic_shape=shape,
            local_shape=shape,
            padded_shape=shape,
            launch_shape=shape,
            dtype=dtype,
            deps=deps,
            mte2_bytes=mte2_bytes,
            mte3_bytes=mte3_bytes,
            hbm_bytes=hbm_bytes,
            metadata=metadata,
        )

    a5_case = _compose_dense_gqa_case(GEN5_DT_SKU, tp=ATTN_TP_SHARD)
    a5_dp = datapath_for_die(a5_case.machine.dies[0])
    concat_op = _make_attn_op(
        "l0.paged_mla_query_concat_tnd",
        "copy",
        (1, ATTN_FLASH_HEADS, ATTN_FLASH_KVR),
        dtype="bf16",
        mte2_bytes=float(ATTN_FLASH_HEADS * ATTN_FLASH_KVR * 2),
        mte3_bytes=float(ATTN_FLASH_HEADS * ATTN_FLASH_KVR * 2),
        hbm_bytes=float(ATTN_FLASH_HEADS * ATTN_FLASH_KVR * 4),
    )
    base_mla_meta = (
        ("aclnn_symbol", FLASH_ABI),
        ("paged_mla_geometry", {
            "native_abi": FLASH_ABI,
            "heads": ATTN_FLASH_HEADS,
            "active_sequence_count": 1,
            "effective_kv_splits": 1,
            "kv_lengths": (ATTN_DECODE_CONTEXT,),
        }),
    )
    bad_flash_op = _make_attn_op(
        "l0.paged_mla_decode_bad",
        "attention",
        (1, ATTN_FLASH_HEADS, ATTN_FLASH_NOPE),
        dtype="bf16",
        deps=(concat_op.op_id,),
        metadata=base_mla_meta + (
            ("flash_mla_score_slots", ATTN_DOUBLE_SCORE_SLOT),
            ("flash_mla_release_stages", ("score_release0", "score_release1")),
        ),
    )
    good_flash_op = _make_attn_op(
        "l0.paged_mla_decode_good",
        "attention",
        (1, ATTN_FLASH_HEADS, ATTN_FLASH_NOPE),
        dtype="bf16",
        deps=(concat_op.op_id,),
        metadata=base_mla_meta + (
            ("flash_mla_score_slots", ATTN_SINGLE_SCORE_SLOT),
            ("flash_mla_release_stages", ("score_release0",)),
        ),
    )
    slot_ref = StateSlotRef("l0.mla_kv", "mla_latent_rope", "target", 0, "target.l0.mla_kv")
    bad_region = SemanticRegion(
        region_id="target:s0:l0:latent_attn_bad",
        kind="latent_attention",
        subgraph_kind="mla_attention",
        scope="target",
        stage=0,
        layer=0,
        op_ids=(concat_op.op_id, bad_flash_op.op_id),
        state_slots=(slot_ref,),
    )
    bad_cands, bad_rejs = generate_forward_witness_candidates(
        SimpleNamespace(atomic_ops=(concat_op, bad_flash_op), semantic_regions=(bad_region,)),
        **_witness_hw(a5_dp),
        families=(WITNESS_FAMILY_ATTENTION_MLA_SPARSE,),
    )
    assert any(r.reason == "flash_mla_single_score_slot_required" for r in bad_rejs)
    assert not any(c.candidate_id.startswith("flash_mla:") for c in bad_cands)

    good_region = SemanticRegion(
        region_id="target:s0:l0:latent_attn_good",
        kind="latent_attention",
        subgraph_kind="mla_attention",
        scope="target",
        stage=0,
        layer=0,
        op_ids=(concat_op.op_id, good_flash_op.op_id),
        state_slots=(slot_ref,),
    )
    good_cands, good_rejs = generate_forward_witness_candidates(
        SimpleNamespace(atomic_ops=(concat_op, good_flash_op), semantic_regions=(good_region,)),
        **_witness_hw(a5_dp),
        families=(WITNESS_FAMILY_ATTENTION_MLA_SPARSE,),
    )
    assert not any(r.reason == "flash_mla_single_score_slot_required" for r in good_rejs)
    flash_cands = [c for c in good_cands if c.candidate_id.startswith("flash_mla:")]
    assert len(flash_cands) == 1
    prov = dict(flash_cands[0].provenance)
    assert prov.get("flash_mla_score_slots") == "1"
    assert prov.get("flash_mla_release_stages") == "score_release0"

    # Fail-closed UB capacity overflow ratchet: ub_peak > ub_wall emits ub_capacity_overflow and ZERO clamped FuseRegions.
    tiny_ub_dp = replace(a5_dp, buffers=tuple((k, MOE_TINY_SRAM_BYTES if k == "ub" else v) for k, v in a5_dp.buffers))
    ok_ub_ovf, reason_ub_ovf = validate_flash_mla_score_slot_sync(
        is_flash=True, score_slots=ATTN_SINGLE_SCORE_SLOT, release_stages=("score_release0",),
        required_ub_bytes=MOE_TINY_SRAM_BYTES * 2, available_ub_bytes=MOE_TINY_SRAM_BYTES,
    )
    assert not ok_ub_ovf and reason_ub_ovf == "ub_capacity_overflow"
    ovf_cands, ovf_rejs = generate_forward_witness_candidates(
        SimpleNamespace(atomic_ops=(concat_op, good_flash_op), semantic_regions=(good_region,)),
        **_witness_hw(tiny_ub_dp),
        families=(WITNESS_FAMILY_ATTENTION_MLA_SPARSE,),
    )
    assert any(r.reason == "ub_capacity_overflow" for r in ovf_rejs)
    assert not any(isinstance(op_e, FuseRegion) for c in ovf_cands for op_e in c.operations)

    # Direct K3 DSL forward witness binding on A5 for MLA_PROLOG, QSLI, and MQSMLA.
    prolog_op = _make_attn_op(
        "l0.mla_prolog_dsl",
        "mla",
        (ATTN_PREFILL_TOKENS, ATTN_FLASH_HIDDEN_DIM),
        dtype="bf16",
        metadata=(
            ("dsl_kernel", MLA_PROLOG),
            ("dsl_problem", MlaPrologProblem(
                tokens=ATTN_PREFILL_TOKENS,
                dim=ATTN_FLASH_HIDDEN_DIM,
                q_lora=ATTN_FLASH_Q_LORA,
                kvr=ATTN_FLASH_KVR,
                heads=ATTN_FLASH_HEADS,
                q_nope=ATTN_FLASH_NOPE,
                rope=ATTN_FLASH_ROPE,
            )),
        ),
    )
    qsli_op = _make_attn_op(
        "l0.qsli_dsl",
        "indexer",
        (1, ATTN_QSLI_TOPK),
        dtype="fp8",
        deps=(prolog_op.op_id,),
        metadata=(
            ("dsl_kernel", QSLI),
            ("dsl_problem", QsliProblem(
                query_rows=1,
                candidates=ATTN_QSLI_CANDIDATES,
                topk=ATTN_QSLI_TOPK,
            )),
        ),
    )
    mqs_op = _make_attn_op(
        "l0.mqsmla_dsl",
        "attention",
        (1, ATTN_FLASH_HEADS, ATTN_FLASH_NOPE),
        dtype="bf16",
        deps=(qsli_op.op_id,),
        metadata=(
            ("dsl_kernel", MQSMLA),
            ("dsl_problem", MixedQuantSparseMlaProblem(
                n_ori=ATTN_MQS_ORI,
                n_cmp=ATTN_MQS_CMP,
                queries=1,
                heads=ATTN_FLASH_HEADS,
            )),
            ("flash_mla_score_slots", ATTN_SINGLE_SCORE_SLOT),
            ("flash_mla_release_stages", ("score_release0",)),
        ),
    )
    dsa_slot = StateSlotRef("l0.dsa_idx", "dsa_sparse_index", "target", 0, "target.l0.dsa_idx")
    dsl_region = SemanticRegion(
        region_id="target:s0:l0:latent_dsa_dsl",
        kind="latent_attention",
        subgraph_kind="dsa_attention",
        scope="target",
        stage=0,
        layer=0,
        op_ids=(prolog_op.op_id, qsli_op.op_id, mqs_op.op_id),
        state_slots=(slot_ref, dsa_slot),
    )
    dsl_cands, dsl_rejs = generate_forward_witness_candidates(
        SimpleNamespace(atomic_ops=(prolog_op, qsli_op, mqs_op), semantic_regions=(dsl_region,)),
        **_witness_hw(a5_dp),
        families=(WITNESS_FAMILY_ATTENTION_MLA_SPARSE,),
    )
    assert not dsl_rejs, f"unexpected K3 DSL rejections on A5: {dsl_rejs}"
    dsl_kernel_prefixes = {
        c.dsl_spec.kernel_id.rsplit(".", 1)[0]
        for c in dsl_cands
        if isinstance(c.dsl_spec, DslKernelSpec)
    }
    assert {MLA_PROLOG, QSLI, MQSMLA} <= dsl_kernel_prefixes
    assert all(
        isinstance(c.operations[0], SelectTemplate) and c.operations[0].tier == "K3"
        for c in dsl_cands
        if c.candidate_id.startswith("attn_dsl:")
    )
    assert all(c.extra_hbm_workspace_bytes > 0 for c in dsl_cands if c.candidate_id.startswith("attn_dsl:"))


@pytest.mark.parametrize("sku", BODY_DEFAULT_SKUS)
@pytest.mark.parametrize("model_id", ("deepseek-v3.2", "gemma-4-31b"))
def test_forward_attention_mla_sparse_dsl_witness_and_dual_track_bounds(sku: str, model_id: str) -> None:
    """Pass 4.2b-1c1: forward Attention/MLA/Sparse K3 witnesses + zero-clamping Theorems 1 & 2."""
    pt = load_primitives(sku)
    is_mla = model_id == "deepseek-v3.2"
    req = (
        StepRequest(phase="decode", tokens=1, context=ATTN_DECODE_CONTEXT, sequences=1, scope="body")
        if is_mla
        else StepRequest(phase="prefill", tokens=ATTN_PREFILL_TOKENS, context=0, sequences=1, scope="body")
    )

    case = _compose_attention_case(model_id, sku, quant="bf16", tp=ATTN_TP_SHARD, layers=ATTN_SINGLE_LAYER)
    report = solve_five_level_ladder(case, req, primitive_table=pt, max_trials=LADDER_MAX_TRIALS)
    assert report.dual_certificate.bound_scope == "current_op"
    assert report.global_dual_certificate is not None
    assert report.global_dual_certificate.bound_scope == "global_pre_lowering"
    assert report.dual_track_bounds is not None

    dt = report.dual_track_bounds
    assert 0 < dt.l_global_ns <= dt.l_cur_ship_ns <= dt.u_cur_ns <= dt.t_sim_ns
    assert 0 < dt.l_global_ns <= dt.l_cur_fused_ns <= dt.u_fused_ns <= dt.u_cur_ns <= dt.t_sim_ns
    assert report.ladder.l_global_ns == report.global_dual_certificate.l_star_lean_ns

    eager_case = _compose_attention_case(
        model_id, sku, quant="bf16", tp=ATTN_TP_SHARD, layers=ATTN_SINGLE_LAYER, raw_eager=True,
    )
    dossier = prepare_scenario(
        ScenarioRequest(eager_case, req, "raw-eager", primitive_table=pt),
        primitive_table=pt,
    )
    baseline_scen = _baseline(dossier.handle, dossier.mainline_plan).scenario
    expected_kind = "latent_attention" if is_mla else "softmax_attention"
    attn_regions = tuple(
        reg for reg in getattr(baseline_scen, "semantic_regions", ()) if reg.kind == expected_kind
    )
    assert attn_regions, f"expected SemanticRegion(kind={expected_kind!r}) for {model_id}"
    attn_region_ids = {reg.region_id for reg in attn_regions}
    slot_kinds = {slot.kind for reg in attn_regions for slot in reg.state_slots}
    if is_mla:
        assert "mla_latent_rope" in slot_kinds
    else:
        assert slot_kinds & {"swa_window", "standard_kv"}

    attn_cands, attn_rejs = generate_forward_witness_candidates(
        dossier,
        **_witness_hw(dossier),
        families=(WITNESS_FAMILY_ATTENTION_MLA_SPARSE,),
    )
    assert attn_cands, f"expected forward attention_mla_sparse witnesses on {model_id} ({sku})"
    assert all(set(cand.region_ids).issubset(attn_region_ids) for cand in attn_cands)
    if is_mla and sku == GEN5_DT_SKU:
        assert any(isinstance(cand.dsl_spec, DslKernelSpec) for cand in attn_cands), (
            f"expected real K3 DslKernelSpec witness on A5 {model_id}; rejs={attn_rejs}"
        )
    if is_mla and sku == GEN3_SKU:
        assert any(
            rej.reason in {"dsl_requires_arch35", "qsli_requires_native_mxfp4"}
            for rej in attn_rejs
        ), f"expected structured Arch35-only K3 rejection on A3 {model_id}; rejs={attn_rejs}"

    fw_res = evaluate_forward_witnesses(dossier, attn_cands[:4], primitive_table=pt)
    assert fw_res.best_wall_ns <= fw_res.identity_wall_ns
    assert fw_res.memory_receipt.allocation_digest
    assert sum(dur for _, dur in fw_res.exposed_intervals) == fw_res.best_wall_ns


def test_linear_attn_wy_state_residency_and_recover_ssm_legality_gates() -> None:
    """Pass 4.2b-1c2: WY q(q-1)/2 compute, FP32 UB residency, RecoverSSM depth, K3 DSL, and receipt digest."""
    assert len(FORWARD_WITNESS_FAMILIES) == LIN_ALL_FAMILY_COUNT
    assert WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM in FORWARD_WITNESS_FAMILIES

    pt_gen5 = load_primitives(GEN5_DT_SKU)
    gdn_case = _compose_moe_case("qwen3.8-flash-next", GEN5_DT_SKU, quant="bf16", ep=MOE_FAST_EP_SHARD, layers=MOE_SINGLE_LAYER)
    a5_dp = datapath_for_die(gdn_case.machine.dies[0])
    gdn_kw = dict(hq=LIN_GDN_KEY_HEADS, hk=LIN_GDN_KEY_HEADS, hv=LIN_GDN_VAL_HEADS, dk=LIN_HEAD_DIM, dv=LIN_HEAD_DIM, datapath=a5_dp)
    kda_kw = dict(hq=LIN_KDA_HEADS, hk=LIN_KDA_HEADS, hv=LIN_KDA_HEADS, dk=LIN_HEAD_DIM, dv=LIN_HEAD_DIM, datapath=a5_dp)

    wy_ref_spec = compute_wy_chunk_work(LIN_SPEC_Q, LIN_HEAD_DIM, LIN_HEAD_DIM, LIN_CHUNK_TOKENS)
    spec_ok = validate_linear_attn_wy_and_state_equivalence(
        operation="gdn_recurrent", lengths=(LIN_SPEC_Q,), chunk_tokens=LIN_SPEC_Q,
        is_recover_ssm=True, rollback_depth=LIN_SPEC_Q, recover_family="gdn", **gdn_kw,
    )
    assert isinstance(spec_ok, LinearAttnWyStateCheck) and spec_ok.passed
    assert spec_ok.strict_lower_pairs == LIN_SPEC_PAIRS and spec_ok.wy_transform_flops > 0
    assert spec_ok.wy_vector_ops == wy_ref_spec.vector_ops and 0 < spec_ok.owner_ub_bytes <= spec_ok.ub_wall_bytes
    assert spec_ok.snapshot_ring_bytes > 0

    chunk_ok = validate_linear_attn_wy_and_state_equivalence(
        operation="gdn_prefill", lengths=(LIN_CHUNK_TOKENS,), chunk_tokens=LIN_CHUNK_TOKENS, **gdn_kw,
    )
    assert chunk_ok.passed and chunk_ok.strict_lower_pairs == LIN_CHUNK_PAIRS and chunk_ok.wy_transform_flops > 0

    wy_omitted = validate_linear_attn_wy_and_state_equivalence(
        operation="gdn_prefill", lengths=(LIN_SPEC_Q,), chunk_tokens=LIN_SPEC_Q, wy_transform_flops_accounted=0, **gdn_kw,
    )
    assert not wy_omitted.passed and wy_omitted.reason == "linear_attn_wy_transform_omitted"

    fp16_trunc = validate_linear_attn_wy_and_state_equivalence(
        operation="kda_prefill", lengths=(LIN_SPEC_Q,), chunk_tokens=LIN_SPEC_Q, state_dtype="fp16", **kda_kw,
    )
    assert not fp16_trunc.passed and fp16_trunc.reason == "linear_attn_state_precision_mismatch"

    ub_overflow = validate_linear_attn_wy_and_state_equivalence(
        operation="kda_prefill", lengths=(LIN_CHUNK_TOKENS,), chunk_tokens=LIN_CHUNK_TOKENS,
        bv=LIN_OVERFLOW_TILE, bk=LIN_OVERFLOW_TILE, live_copies=LIN_DOUBLE_COPIES, **kda_kw,
    )
    assert not ub_overflow.passed and ub_overflow.reason == "linear_attn_state_ub_overflow"

    bad_depth = validate_linear_attn_wy_and_state_equivalence(
        operation="recover_ssm_commit", lengths=(LIN_SPEC_Q,), chunk_tokens=1,
        is_recover_ssm=True, rollback_depth=0, recover_family="gdn", **gdn_kw,
    )
    assert not bad_depth.passed and bad_depth.reason == "recover_ssm_rollback_depth_invalid"

    spec_large = validate_linear_attn_wy_and_state_equivalence(
        operation="gdn_recurrent", lengths=(LIN_SPEC_Q,), chunk_tokens=LIN_SPEC_Q,
        is_recover_ssm=True, rollback_depth=LIN_SPEC_Q * 2, recover_family="gdn", **gdn_kw,
    )
    assert spec_large.passed and spec_large.snapshot_ring_bytes > spec_ok.snapshot_ring_bytes

    req = StepRequest(phase="prefill", tokens=MOE_PREFILL_TOKENS, context=0, sequences=1, scope="body")
    dossier = prepare_scenario(ScenarioRequest(gdn_case, req, "vllm-ascend", primitive_table=pt_gen5), primitive_table=pt_gen5)
    base_eval = evaluate_forward_witnesses(dossier, (), primitive_table=pt_gen5).best_eval
    r_small, rej_small = recompute_witness_memory_receipt(
        gdn_case, req, plan=dossier.mainline_plan, applied=base_eval.applied, region_summaries=base_eval.region_summaries,
        step_eval=base_eval.step_eval, extra_workspace_bytes=spec_ok.snapshot_ring_bytes, candidate_id="recover_ssm_ring_d1",
    )
    r_large, rej_large = recompute_witness_memory_receipt(
        gdn_case, req, plan=dossier.mainline_plan, applied=base_eval.applied, region_summaries=base_eval.region_summaries,
        step_eval=base_eval.step_eval, extra_workspace_bytes=spec_large.snapshot_ring_bytes, candidate_id="recover_ssm_ring_d4",
    )
    assert rej_small is None and rej_large is None and r_small.allocation_digest != r_large.allocation_digest

    def _dsl_op(op_id: str, family: str, meta: tuple[tuple[str, object], ...]) -> OpSpec:
        shape = (LIN_CHUNK_TOKENS, LIN_KDA_HEADS, LIN_HEAD_DIM)
        return OpSpec(
            op_id=op_id, stage=0, layer=0, phase="prefill", requests=("req0",), family=family, recipe=family,
            semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape, dtype="bf16", metadata=meta,
        )

    flash_op = _dsl_op("l0.flash_kda_dsl", "kda", (
        ("dsl_kernel", FLASH_KDA),
        ("dsl_problem", FlashKdaProblem(lengths=(LIN_CHUNK_TOKENS,), value_heads=LIN_KDA_HEADS, query_heads=LIN_KDA_HEADS)),
    ))
    mega_op = _dsl_op("l0.mega_kda_dsl", "kda", (
        ("dsl_kernel", MEGA_KDA),
        ("dsl_problem", MegaRecurrentKdaProblem(batch=1, tp=LIN_MEGA_TP, sequence=LIN_MEGA_SEQ, num_heads=LIN_MEGA_HEADS, hidden_size=LIN_MEGA_HIDDEN)),
    ))
    commit_op = _dsl_op("l0.commit_kda_dsl", "recover_ssm", (
        ("dsl_kernel", COMMIT_KDA),
        ("dsl_problem", CommitRecurrentKdaProblem(accepted=LIN_COMMIT_ACCEPTED, heads=LIN_KDA_HEADS, replay_capacity=LIN_ROLLBACK_DEPTH_LARGE)),
        ("rollback_depth", LIN_ROLLBACK_DEPTH_LARGE),
    ))
    bad_commit_op = _dsl_op("l0.commit_kda_bad", "recover_ssm", (
        ("dsl_kernel", COMMIT_KDA),
        ("dsl_problem", CommitRecurrentKdaProblem(accepted=LIN_COMMIT_ACCEPTED, heads=LIN_KDA_HEADS)),
        ("rollback_depth", 0),
    ))
    lin_slot = StateSlotRef("l0.kda_state", "linear_conv_recurrent", "target", 0, "target.l0.kda_state")
    rec_slot = StateSlotRef("l0.kda_ring", "recover_ssm_ring", "target", 0, "target.l0.kda_state", "commit", LIN_ROLLBACK_DEPTH_LARGE)
    kda_reg = SemanticRegion("target:s0:l0:kda_dsl", "linear_attention", "kda_linear_attn", "target", 0, 0, (flash_op.op_id, mega_op.op_id), state_slots=(lin_slot,))
    rec_reg = SemanticRegion("target:s0:l0:rec_dsl", "speculative_control", "spec_decode", "target", 0, 0, (commit_op.op_id, bad_commit_op.op_id), state_slots=(rec_slot,))
    dsl_cands, dsl_rejs = generate_forward_witness_candidates(
        SimpleNamespace(atomic_ops=(flash_op, mega_op, commit_op, bad_commit_op), semantic_regions=(kda_reg, rec_reg)),
        **_witness_hw(a5_dp),
        families=(WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,),
    )
    assert any(r.reason == "recover_ssm_rollback_depth_invalid" for r in dsl_rejs)
    prefixes = {c.dsl_spec.kernel_id.rsplit(".", 1)[0] for c in dsl_cands if isinstance(c.dsl_spec, DslKernelSpec)}
    assert {FLASH_KDA, MEGA_KDA, COMMIT_KDA} <= prefixes
    assert all(isinstance(c.operations[0], SelectTemplate) and c.operations[0].tier == "K3" for c in dsl_cands if c.candidate_id.startswith("linear_dsl:"))
    assert all(c.extra_hbm_workspace_bytes > 0 for c in dsl_cands if c.candidate_id.startswith("linear_dsl:"))


@pytest.mark.parametrize("sku", BODY_DEFAULT_SKUS)
@pytest.mark.parametrize("model_id", ("kimi-k3.1", "qwen3.8-flash-next"))
def test_forward_linear_attn_recover_ssm_all_families_dual_track_bounds(sku: str, model_id: str) -> None:
    """Pass 4.2b-1c2: all-5-family end-to-end KDA/GDN WY + RecoverSSM witnesses and Theorems 1 & 2."""
    pt = load_primitives(sku)
    req = StepRequest(phase="prefill", tokens=MOE_PREFILL_TOKENS, context=0, sequences=1, scope="body")
    layers = MOE_LAYER_COUNT if model_id == "kimi-k3.1" else MOE_SINGLE_LAYER
    case = _compose_moe_case(model_id, sku, quant="bf16", ep=MOE_FAST_EP_SHARD, layers=layers)
    report = solve_five_level_ladder(case, req, primitive_table=pt, max_trials=LADDER_MAX_TRIALS)
    assert report.dual_certificate.bound_scope == "current_op"
    assert report.global_dual_certificate is not None
    assert report.global_dual_certificate.bound_scope == "global_pre_lowering"
    assert report.dual_track_bounds is not None

    dt = report.dual_track_bounds
    assert 0 < dt.l_global_ns <= dt.l_cur_ship_ns <= dt.u_cur_ns <= dt.t_sim_ns
    assert 0 < dt.l_global_ns <= dt.l_cur_fused_ns <= dt.u_fused_ns <= dt.u_cur_ns <= dt.t_sim_ns
    assert report.ladder.l_global_ns == report.global_dual_certificate.l_star_lean_ns

    eager_case = _compose_moe_case(model_id, sku, quant="bf16", ep=MOE_FAST_EP_SHARD, layers=layers, raw_eager=True)
    dossier = prepare_scenario(ScenarioRequest(eager_case, req, "raw-eager", primitive_table=pt), primitive_table=pt)
    baseline_scen = _baseline(dossier.handle, dossier.mainline_plan).scenario
    lin_regions = tuple(reg for reg in getattr(baseline_scen, "semantic_regions", ()) if reg.kind == "linear_attention")
    assert lin_regions, f"expected SemanticRegion(kind='linear_attention') for {model_id}"
    allowed_ids = {reg.region_id for reg in getattr(baseline_scen, "semantic_regions", ()) if reg.kind in {"linear_attention", "speculative_control"}}
    assert any(slot.kind == "linear_conv_recurrent" for reg in lin_regions for slot in reg.state_slots)

    lin_cands, lin_rejs = generate_forward_witness_candidates(
        dossier, **_witness_hw(dossier), families=(WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,),
    )
    assert lin_cands, f"expected forward linear_attn_recover_ssm witnesses on {model_id} ({sku})"
    assert all(set(cand.region_ids).issubset(allowed_ids) for cand in lin_cands)
    if model_id == "kimi-k3.1" and sku == GEN5_DT_SKU:
        assert any(isinstance(c.dsl_spec, DslKernelSpec) and c.dsl_spec.kernel_id.startswith(FLASH_KDA) for c in lin_cands), f"rejs={lin_rejs}"
    if model_id == "kimi-k3.1" and sku == GEN3_SKU:
        assert any(r.reason == "dsl_requires_arch35" for r in lin_rejs), f"rejs={lin_rejs}"
    if model_id == "qwen3.8-flash-next" and sku == GEN5_DT_SKU:
        assert any(dict(c.provenance).get("linear_path") == "arch35_gdn_wy_chunk32" for c in lin_cands), f"cands={lin_cands}"
    if model_id == "qwen3.8-flash-next" and sku == GEN3_SKU:
        assert any(r.reason == "gdn_chunk32_requires_arch35" for r in lin_rejs), f"rejs={lin_rejs}"

    fw_res = evaluate_forward_witnesses(dossier, lin_cands[:2], primitive_table=pt)
    assert fw_res.best_wall_ns <= fw_res.identity_wall_ns
    assert fw_res.memory_receipt.allocation_digest
    assert sum(dur for _, dur in fw_res.exposed_intervals) == fw_res.best_wall_ns
    assert verify_attribution_conservation(dt.attributions, t_sim_ns=dt.t_sim_ns, u_fused_ns=dt.u_fused_ns) == 0


LADDER_PATH = SIM_SRC_ROOT / "mindie_sim" / "optimization" / "ladder.py"
ABI_ATTR_PATH = SIM_SRC_ROOT / "mindie_sim" / "optimization" / "abi_attribution.py"
_BANNED_LADDER_TOKENS = frozenset({
    'mindie_agent.sim.rewrite.algebra', "SemanticAuditTrigger", "DEFAULT_SHIPPING_STACK_PASSES",
    "discover_algebraic_rewrites_for_ops", "_algebraic_proposals_for_scenario",
    "_catlass_proposals", "_dsl_proposals", "_matrix_problem",
})
_BANNED_ABI_ATTR_IMPORTS = frozenset({"fusion_witness", "rewrite.algebra"})
ATTR_T_SIM_NS, ATTR_AFTER_1_NS, ATTR_AFTER_2_NS = 10_000, 8_200, 6_900
ATTR_AFTER_3_NS, ATTR_AFTER_4_NS, ATTR_U_FUSED_NS, ATTR_L_GLOBAL_NS = 6_100, 5_500, 5_000, 4_200
ATTR_M_DIM, ATTR_K_VALID, ATTR_K_TOO_SMALL, ATTR_N_DIM, ATTR_TP_WS = 32, 512, 128, 1024, 2


def _make_comm_mm_query(
    *, abi_id: str, version: str, sku_id: str, out_m: int,
    k_dim: int = ATTR_K_VALID, enabled_passes: frozenset[str] = frozenset(),
) -> AbiQueryKey:
    return AbiQueryKey(
        soc_arch="A5", sku_id=sku_id, abi_id=abi_id, graph_motif=abi_id,
        model_scope="target", draft_quant_mode="none", pr_track="shipping",
        operands=(
            OperandPortSig("x1", "bf16", "ND", False, (ATTR_M_DIM, k_dim), "dense", (), "none", ()),
            OperandPortSig("x2", "bf16", "ND", False, (k_dim, ATTR_N_DIM), "dense", (), "none", ()),
        ),
        outputs=(OperandPortSig("y", "bf16", "ND", False, (out_m, ATTR_N_DIM), "dense", (), "none", ()),),
        rank_placement="ub_ccu_intramachine", world_size=ATTR_TP_WS, comm_group_id="tp",
        comm_domain_width=ATTR_TP_WS, comm_dtype="bf16", reduction_kind="none",
        activation_kind="none", activation_params=(), has_bias=False, has_active_mask=False,
        dispatch_quant_mode=-1, shared_experts_per_rank=0, top_k=0, moe_expert_num=0,
        qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False, pcp_size=1,
        kv_cache_dtype="none", has_kpool_indexer=False, dcp_size=1, is_act_and_mul=False,
        enabled_stack_passes=enabled_passes, stack_or_cann_version=version,
    )


def test_one_way_abi_attribution_five_categories_and_single_billing_conservation() -> None:
    """Pass 4.2b-2a: 5-category read-only ABI attribution, single-billing telescope, and non-mutation."""
    reg = default_abi_registry()
    ver, sku = reg.get_snapshot("A5").stack_or_cann_version, default_sku_for_arch("A5")
    shipping_list = [KernelBinding(kernel_id="aclnnAllGatherMatmulV2", backend="HCCL/MC2", arch_family="A5", readiness="shipping")]

    ag_m, rs_m = ATTR_M_DIM * ATTR_TP_WS, ATTR_M_DIM // ATTR_TP_WS
    q_tune = _make_comm_mm_query(abi_id="aclnnAllGatherMatmulV2", version=ver, sku_id=sku, out_m=ag_m)
    q_fwk = _make_comm_mm_query(abi_id="aclnnMatmulReduceScatterV2", version=ver, sku_id=sku, out_m=rs_m, enabled_passes=frozenset({"mm_reduce_scatter_fusion"}))
    q_ext = _make_comm_mm_query(abi_id="aclnnAllGatherMatmulV2", version=ver, sku_id=sku, out_m=ag_m, k_dim=ATTR_K_TOO_SMALL)
    q_new = _make_comm_mm_query(abi_id="catlass.custom_fused_epilogue_witness", version=ver, sku_id=sku, out_m=ag_m)
    q_rev = _make_comm_mm_query(abi_id="aclnnAllGatherMatmulV2", version="cann-0.0.0-mismatch", sku_id=sku, out_m=ag_m)

    steps = [
        WitnessAttributionStep("r_tune", ATTR_T_SIM_NS, ATTR_AFTER_1_NS, q_tune),
        WitnessAttributionStep("r_overlap_dup", ATTR_T_SIM_NS, ATTR_AFTER_1_NS, q_fwk),
        WitnessAttributionStep("r_fwk", ATTR_AFTER_1_NS, ATTR_AFTER_2_NS, q_fwk),
        WitnessAttributionStep("r_extend", ATTR_AFTER_2_NS, ATTR_AFTER_3_NS, q_ext),
        WitnessAttributionStep("r_new_op", ATTR_AFTER_3_NS, ATTR_AFTER_4_NS, q_new),
        WitnessAttributionStep("r_unresolved_rev", ATTR_AFTER_4_NS, ATTR_U_FUSED_NS, q_rev),
    ]
    steps_before, ship_before, archs_before = list(steps), list(shipping_list), set(reg.archs)
    records = attribute_witness_gains(
        steps, t_sim_ns=ATTR_T_SIM_NS, u_fused_ns=ATTR_U_FUSED_NS,
        shipping_bindings=shipping_list, abi_registry=reg,
    )
    assert steps == steps_before and shipping_list == ship_before and set(reg.archs) == archs_before
    assert tuple(r.category for r in records) == ("tune", "framework_integration", "extend_abi", "new_op", "unresolved")
    assert "admitted_shipping_bound:" in records[0].detail and "admitted_shipping_unbound:" in records[1].detail
    assert "rejected_shape_or_align:" in records[2].detail and "rejected_unprobed:" in records[3].detail
    assert "rejected_build_revision_mismatch:" in records[4].detail
    assert all(r.region_id != "r_overlap_dup" for r in records)
    assert verify_attribution_conservation(records, t_sim_ns=ATTR_T_SIM_NS, u_fused_ns=ATTR_U_FUSED_NS) == 0
    dt = DualTrackBoundSummary(
        t_sim_ns=ATTR_T_SIM_NS, l_global_ns=ATTR_L_GLOBAL_NS, l_cur_ship_ns=ATTR_L_GLOBAL_NS,
        l_cur_fused_ns=ATTR_L_GLOBAL_NS, u_cur_ns=ATTR_T_SIM_NS, u_fused_ns=ATTR_U_FUSED_NS,
        attributions=records,
    )
    assert sum(r.attributed_gain_ns for r in dt.attributions) == dt.gap_witness_fused_ns
    double_billed = (*records, EngineeringAttributionRecord("r_double", "tune", 1))
    assert verify_attribution_conservation(double_billed, t_sim_ns=ATTR_T_SIM_NS, u_fused_ns=ATTR_U_FUSED_NS) == 1

    a2_only_reg = ProbedAbiRegistry({"A2": reg.get_snapshot("A2")})
    missing_recs = attribute_witness_gains(
        (WitnessAttributionStep("r_missing_snap", ATTR_T_SIM_NS, ATTR_U_FUSED_NS, q_tune),),
        t_sim_ns=ATTR_T_SIM_NS, u_fused_ns=ATTR_U_FUSED_NS,
        shipping_bindings=(), abi_registry=a2_only_reg,
    )
    assert [r.category for r in missing_recs] == ["unresolved"]
    assert "catalog_snapshot_missing:A5" in missing_recs[0].detail
    assert sum(r.attributed_gain_ns for r in missing_recs) == ATTR_T_SIM_NS - ATTR_U_FUSED_NS
    assert compute_unmapped_global_residual_ns(u_fused_ns=ATTR_U_FUSED_NS, l_global_ns=ATTR_L_GLOBAL_NS) == ATTR_U_FUSED_NS - ATTR_L_GLOBAL_NS
    with pytest.raises(ModelingError, match="dual_track_attribution_conservation_violated"):
        DualTrackBoundSummary(
            ATTR_T_SIM_NS, ATTR_L_GLOBAL_NS, ATTR_L_GLOBAL_NS, ATTR_L_GLOBAL_NS, ATTR_T_SIM_NS, ATTR_U_FUSED_NS,
        )


def test_ladder_and_abi_attribution_ast_cutover_firewall() -> None:
    """Pass 4.2b-2a: ladder.py has zero rewrite.algebra/reverse-proposal imports; abi_attribution is one-way."""
    for path, banned in ((LADDER_PATH, _BANNED_LADDER_TOKENS), (ABI_ATTR_PATH, _BANNED_ABI_ATTR_IMPORTS)):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(tok in alias.name for tok in banned), alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not any(tok in mod for tok in banned), mod
                for alias in node.names:
                    assert alias.name not in banned, f"{mod}.{alias.name}"
            elif isinstance(node, ast.Name) and path == LADDER_PATH:
                assert node.id not in banned, node.id
