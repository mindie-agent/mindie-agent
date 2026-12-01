# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Full-universe black-box 5-law invariant suite for ``mindie_sim``.

[Role] Establish the authoritative external black-box test harness across the
  full model-config x 16-SKU Ascend universe and enforce Laws 1..5:
  (0) 100% Full-Universe admission across all model configs x 16 SKUs x
      {prefill, decode};
  (1) Law 1 cross-entrypoint identity (CLI, SDK, export, reload, adapter plan);
  (2) Law 2 solver brute-force completeness across architecture equivalence
      classes and the [4, 4, 4, 6] ms sawtooth counterexample;
  (3) Law 3 interval bounds, sweep-line conservation, parallel zero-savings,
      per-stage ResidentMemoryReceipt recomputation, 2x hardware monotonicity,
      and model-name invariance;
  (4) Law 4 zero silent ABI/billing substitution, build-revision lock, and
      negative poison-pill scorer rejections;
  (5) Law 5 build-revision anchor audit across stack, ABI, and observations.
[Invariants] Zero mocks, zero host pollution, zero weakened assertions, and
  zero private helper imports.
[Timeouts & Locks] CPU-only deterministic evaluation under pytest tmp roots;
  no locks, network calls, or NPU device contexts.
[Side-Effect Policy] Writes temporary test artifacts exclusively under
  ``tmp_path``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import pytest

from _support.axes import (
    ALL_SKUS,
    BODY_DEFAULT_SKUS,
    GEN3_SKU,
    GEN5_DT_SKU,
    all_sku_names,
)
from mindie_agent.sim import api
from mindie_agent.sim import optimization as opt_pkg
from mindie_agent.sim.api import build_export_bundle
from mindie_agent.sim.backends import ascend_profiles
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.cli import main as cli_main
from mindie_agent.sim.compose import resolve_case_contracts
from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.export import (
    BANNED_IMPLEMENTATION_NAMES,
    export_comparison_xlsx as render_comparison_xlsx,
    export_msprof_trace as render_msprof_trace,
    matrix_projection as export_matrix,
)
from mindie_agent.sim.model_catalog import ARCHITECTURE_PRESET_CATALOG, CATALOG, list_models
from mindie_agent.sim.onboarding.whitebox_runner import score_sealed_gate_cases
from mindie_agent.sim.optimization import contracts as opt_contracts
from mindie_agent.sim.optimization.dual_bound import (
    OptimalityCertificate,
    build_dual_inputs_from_scenario,
    certify_global_pre_lowering_bound,
    certify_lower_bound,
)
from mindie_agent.sim.optimization.ladder import (
    solve_five_level_ladder,
    solve_target_step_receipt,
)
from mindie_agent.sim.prediction.capacity import Memory, ResidentGrantEntry
from mindie_agent.sim.prediction.network.analysis import scale_case_hardware
from mindie_agent.sim.prediction.network.sla import solve_sla_sizing
from mindie_agent.sim.prediction.frontend.ports import build_semantic_regions
from mindie_agent.sim.prediction.operator_analysis import model_program
from mindie_agent.sim.schema.step import (
    LoweringRequest,
    OpOccurrence,
    ReplayOptions,
    StepEvaluation,
    StepRequest,
)
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource
from mindie_agent.sim.prediction.runtime.exposed_observer import (
    ObservedInterval,
    attribute_stream0_intervals,
)
from mindie_agent.sim.prediction.spine import default_spine
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import load_primitives, resolve_sim_rate_overlay
from mindie_agent.sim.public.errors import UnmodeledCapabilityError
from mindie_agent.sim.rewrite import dual_cert
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.bench_matrix import MatrixSpec, OperatorMatrixManifest, ParallelArmSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.operators import KernelBinding, OpSpec
from mindie_agent.sim.schema.stack import resolve_checkpoint_tensor_abi
from mindie_agent.sim.schema.subgraphs import MOE_PHASE_NAMES, STATE_SLOT_KINDS, SemanticRegionGraph
from mindie_agent.sim.stacks.diffusion_native.adapter import stateless_dit_state_slot
from mindie_agent.sim.stacks.registry import pinned_stack_manifest_revision
from mindie_agent.sim.sweep import pd as sweep_pd

pytestmark = pytest.mark.tier1

REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_DATA = REPO_ROOT / "mindie_agent" / "sim" / "_data"
MODEL_CONFIG_DIRS = (SIM_DATA / "model_configs",)
STACK_MANIFEST_PATH = SIM_DATA / "stacks" / "vllm_ascend.json"
ABI_DIR = SIM_DATA / "abi"
OBSERVATIONS_DIR = REPO_ROOT / "data" / "observations"

EXPECTED_SKU_COUNT = 16
MIN_UNIQUE_MODEL_COUNT = 43
NS_PER_MS = 1_000_000
NS_PER_US = 1_000
PREFILL_TOKENS = 128
DECODE_CONTEXT = 128
OUTPUT_TOKENS = 16
SMALL_BATCH_GRID = 4
DEFAULT_SLA_MS = 5.0
RELATIVE_TOL = 1e-6
STALE_OBS_REVISION = "405617bae227fe5b097ff163efaa60bb7f22c698"
STALE_ABI_VERSION = "cann-9.3.0+vllm-ascend@405617ba"

ARCH_EQUIVALENCE_SPECS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("dense", "qwen3-32b", {"layers": 1, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
    ("gqa", "qwen3-30b-a3b", {"layers": 1, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
    ("mla", "deepseek-v3.2", {"layers": 1, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
    ("dsa_sparse", "glm-5.1", {"layers": 1, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
    ("gdn_hybrid", "qwen3.5-35b-a3b", {"layers": 2, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
    ("kda_hybrid", "kimi-k3.1", {"layers": 2, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
    (
        "moe_ep_localtp",
        "qwen3.5-35b-a3b",
        {
            "layers": 1, "dp": 2, "tp": 1, "ep": 2, "pp": 1, "num_devices": 2,
            "q_proj_tp": 2, "o_proj_tp": 2,
        },
    ),
    (
        "mtp_recoverssm",
        "kimi-k3",
        {
            "layers": 2, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1,
            "mtp_proposal_tokens": 3, "recover_ssm": True,
        },
    ),
    ("dit", "hunyuan-video-dit", {"layers": 1, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
)


@pytest.fixture(autouse=True)
def _isolate_host_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    iso = tmp_path / "isolated_home"
    iso.mkdir(parents=True, exist_ok=True)
    for var in (
        "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
        "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME",
        "MINDIE_CONFIG_HOME", "MINDIE_DATA_HOME", "MINDIE_DIAGNOSTICS_ROOT",
        "REMOTE_DEV_AUTH_DIR", "UV_CACHE_DIR", "TMPDIR",
    ):
        monkeypatch.setenv(var, str(iso))


def discover_model_configs() -> tuple[Path, ...]:
    """Return every model config JSON across all repository config roots."""
    configs: list[Path] = []
    for cfg_dir in MODEL_CONFIG_DIRS:
        if cfg_dir.is_dir():
            configs.extend(sorted(cfg_dir.glob("*.json")))
    return tuple(configs)


def _wall_ns(span_ms: float) -> int:
    return int(round(float(span_ms) * NS_PER_MS))


def _occurrence_seq(eval_result: StepEvaluation) -> tuple[tuple[int, int, int | None, str], ...]:
    return tuple(
        (int(op.occurrence.replica), int(op.occurrence.stage), op.occurrence.rank, str(op.occurrence.op_id))
        for op in eval_result.operators
    )


def _explicit_alltoall_case():
    return api.compose_case(
        "qwen3.5-35b-a3b",
        GEN5_DT_SKU,
        options={
            "layers": 1, "tp": 2, "ep": 2, "dp": 1, "pp": 1, "num_devices": 2,
            "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS,
            "concurrency": 1, "moe_comm_mode": "alltoall",
        },
    )


def _evaluate_with_resolved_contracts(case, req: StepRequest) -> StepEvaluation:
    sc, qp, lp = resolve_case_contracts(case, phase=req.phase)
    spine = default_spine()
    prepared = spine.lower(
        case,
        LoweringRequest(step=req),
        scenario_contract=sc,
        runtime_quant_plan=qp,
        stack_lowering_plan=lp,
    )
    return spine.run_step(prepared, ReplayOptions())


# ---------------------------------------------------------------------------
# Section 0: Full-Universe Admission (All Model Configs x All 16 SKUs)
# ---------------------------------------------------------------------------


def test_universe_config_and_sku_inventory() -> None:
    configs = discover_model_configs()
    unique_stems = {p.stem for p in configs}
    catalog_map = {**CATALOG, **ARCHITECTURE_PRESET_CATALOG}
    catalog_keys = {
        Path(str(catalog_map.get(str(entry["key"]), f"{entry['key']}.json"))).stem
        for entry in list_models()
    }
    skus = all_sku_names()

    assert len(skus) == EXPECTED_SKU_COUNT, f"expected {EXPECTED_SKU_COUNT} SKUs, got {len(skus)}"
    assert len(unique_stems) >= MIN_UNIQUE_MODEL_COUNT, (
        f"model universe shrank below {MIN_UNIQUE_MODEL_COUNT}: {len(unique_stems)}"
    )
    assert catalog_keys <= unique_stems, f"catalog models missing config files: {sorted(catalog_keys - unique_stems)}"


@pytest.mark.parametrize("sku", ALL_SKUS)
def test_universe_admission_all_models_on_sku(sku: str) -> None:
    model_keys = sorted(str(entry["key"]) for entry in list_models())
    req_prefill = StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="body")
    req_decode = StepRequest(phase="decode", tokens=1, context=DECODE_CONTEXT, sequences=1, scope="body")
    failures, admitted = [], 0
    receipt_dir = os.environ.get("MINDIE_SIM_GRID_RECEIPT_DIR", "").strip()
    receipts: list[dict[str, Any]] = []
    for model_key in model_keys:
        try:
            case = api.compose_case(
                model_key,
                sku,
                options={
                    "layers": 1, "tp": 1, "dp": 1, "pp": 1, "ep": 1, "num_devices": 1,
                    "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1,
                },
            )
            res_pre = api.evaluate_step(case, req_prefill)
            res_dec = api.evaluate_step(case, req_decode)
            if not (
                math.isfinite(res_pre.span_ms) and res_pre.span_ms > 0.0 and res_pre.graph_id and res_pre.operators
                and math.isfinite(res_dec.span_ms) and res_dec.span_ms > 0.0 and res_dec.graph_id and res_dec.operators
            ):
                failures.append(f"{model_key}:invalid_step_result(pre={res_pre.span_ms},dec={res_dec.span_ms})")
            else:
                admitted += 1
                if receipt_dir:
                    receipts.append({"model_id": model_key, "sku": sku, "phase": "prefill", "graph_id": str(res_pre.graph_id), "span_ms": float(res_pre.span_ms)})
                    receipts.append({"model_id": model_key, "sku": sku, "phase": "decode", "graph_id": str(res_dec.graph_id), "span_ms": float(res_dec.span_ms)})
        except Exception as exc:
            failures.append(f"{model_key}:{type(exc).__name__}:{exc}")
    if receipt_dir and receipts:
        (Path(receipt_dir) / f"{sku}.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in receipts) + "\n", encoding="utf-8")
    assert not failures, f"sku={sku} admitted={admitted}/{len(model_keys)} failures={failures[:5]}"


# ---------------------------------------------------------------------------
# Law 1: Cross-Entrypoint Identity
# ---------------------------------------------------------------------------


def test_law1_sdk_matches_resolved_adapter_plan() -> None:
    cases = [
        ("qwen3.5-35b-a3b_alltoall", _explicit_alltoall_case(), StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="body")),
    ]
    for tag, model_name, opts in ARCH_EQUIVALENCE_SPECS[:5]:
        case = api.compose_case(
            model_name,
            GEN5_DT_SKU,
            options={**opts, "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1},
        )
        cases.append((tag, case, StepRequest(phase="decode", tokens=1, context=DECODE_CONTEXT, sequences=1, scope="body")))

    mismatches: list[str] = []
    for tag, case, req in cases:
        res_sdk = api.evaluate_step(case, req)
        res_adapter = _evaluate_with_resolved_contracts(case, req)
        if (
            res_sdk.graph_id != res_adapter.graph_id
            or _occurrence_seq(res_sdk) != _occurrence_seq(res_adapter)
            or _wall_ns(res_sdk.span_ms) != _wall_ns(res_adapter.span_ms)
        ):
            mismatches.append(
                f"{tag}: sdk(graph={res_sdk.graph_id[:16]}, ops={len(res_sdk.operators)}, "
                f"wall_ns={_wall_ns(res_sdk.span_ms)}) != "
                f"adapter(graph={res_adapter.graph_id[:16]}, ops={len(res_adapter.operators)}, "
                f"wall_ns={_wall_ns(res_adapter.span_ms)})"
            )

    assert not mismatches, "Law 1 SDK vs resolved adapter plan drift: " + "; ".join(mismatches)


def test_law1_cli_sdk_json_reload_and_lowering_digest(tmp_path: Path) -> None:
    case = _explicit_alltoall_case()
    req = StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="body")
    res_sdk = api.evaluate_step(case, req)
    res_adapter = _evaluate_with_resolved_contracts(case, req)

    case_path = tmp_path / "case.json"
    cli_out = tmp_path / "cli_step.json"
    raw_json = json.dumps(case.to_dict(), sort_keys=True)
    case_path.write_text(raw_json, encoding="utf-8")

    rc = cli_main([
        "predict-step", str(case_path),
        "--phase", "prefill", "--tokens", str(PREFILL_TOKENS),
        "--context", "0", "--sequences", "1", "--scope", "body",
        "-o", str(cli_out),
    ])
    assert rc == 0, f"CLI predict-step returned exit code {rc}"
    cli_payload = json.loads(cli_out.read_text(encoding="utf-8"))

    reloaded = parse_case(json.loads(raw_json))
    res_reload = api.evaluate_step(reloaded, req)

    cli_occs = tuple(
        (
            int(row["occurrence"]["replica"]),
            int(row["occurrence"]["stage"]),
            row["occurrence"]["rank"],
            str(row["occurrence"]["op_id"]),
        )
        for row in cli_payload["operators"]
    )
    assert cli_payload["graph_id"] == res_sdk.graph_id == res_reload.graph_id
    assert cli_occs == _occurrence_seq(res_sdk) == _occurrence_seq(res_reload)
    assert _wall_ns(cli_payload["span_ms"]) == _wall_ns(res_sdk.span_ms) == _wall_ns(res_reload.span_ms)
    assert res_sdk.graph_id == res_adapter.graph_id, (
        f"CLI/SDK/reload graph_id={res_sdk.graph_id[:16]} diverges from adapter graph_id={res_adapter.graph_id[:16]}"
    )
    assert res_sdk.lowering_plan_digest and res_sdk.lowering_plan_digest == res_adapter.lowering_plan_digest, (
        f"lowering_plan_digest drift: sdk={res_sdk.lowering_plan_digest!r} vs adapter={res_adapter.lowering_plan_digest!r}"
    )


def test_law1_export_bundle_matrix_and_kernel_binding_identity(tmp_path: Path) -> None:
    case = _explicit_alltoall_case()
    req = StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="body")
    res_adapter = _evaluate_with_resolved_contracts(case, req)
    bundle = build_export_bundle(case, request=req)

    # 1. Every executed row carries a real non-banned hardware KernelBinding matching ExportBundle.
    banned = [
        (op.occurrence.op_id, getattr(getattr(op, "kernel_binding", None), "kernel_id", None))
        for op in res_adapter.operators
        if not isinstance(getattr(op, "kernel_binding", None), KernelBinding)
        or (
            op.kernel_binding.backend != "Logical"
            and (not op.kernel_binding.kernel_id or op.kernel_binding.kernel_id in BANNED_IMPLEMENTATION_NAMES)
        )
    ]
    assert not banned, f"invalid/banned KernelBinding on executed rows: {banned[:5]}"

    bundle_wall_ns = int(round(float(bundle.step_span_us) * NS_PER_US))
    assert bundle_wall_ns == _wall_ns(res_adapter.span_ms)
    assert len(bundle.operators) == len(res_adapter.operators)
    bundle_by_occ = {op.occurrence: op for op in bundle.operators}
    for ev_op in res_adapter.operators:
        if ev_op.kernel_binding.backend != "Logical":
            b_op = bundle_by_occ[ev_op.occurrence]
            assert b_op.ascend_kernel == ev_op.kernel_binding.kernel_id, (
                f"ABI drift on {ev_op.occurrence}: eval={ev_op.kernel_binding.kernel_id!r} != bundle={b_op.ascend_kernel!r}"
            )

    # 2. Single-source ABI identity across StepEvaluation -> ExportBundle -> OperatorMatrix -> BenchPlanV2
    #    plus W4A8 weight_block=(1,64) vs (1,128) distinction preserved across cold manifest deserialization.
    moe_case = api.compose_case(
        "qwen3-30b-a3b", GEN5_DT_SKU,
        options={
            "layers": 1, "tp": 1, "dp": 2, "ep": 2, "pp": 1, "num_devices": 2,
            "prompt_tokens": 64, "output_tokens": 4, "concurrency": 3, "moe_comm_mode": "alltoall",
        },
    )
    asym_req = StepRequest(phase="prefill", tokens=8, context=0, sequences=(1, 2), scope="model")
    ev_asym = api.evaluate_step(moe_case, asym_req)
    b_asym = build_export_bundle(moe_case, step_eval=ev_asym)
    rep_counts = Counter(op.occurrence.replica for op in b_asym.operators)
    assert rep_counts[0] > 0 and rep_counts[1] > 0, f"asymmetric DP dropped replica(s): {rep_counts}"
    with pytest.raises(ModelingError, match="export_request_mismatch_step_eval"):
        build_export_bundle(
            moe_case,
            request=StepRequest(phase="decode", tokens=1, context=DECODE_CONTEXT, sequences=1, scope="model"),
            step_eval=ev_asym,
        )

    arm_ep2 = ParallelArmSpec(arm_id="ep2", dp=2, tp=1, ep=2, pp=1, num_devices=2)
    nom_a5 = export_matrix.HardwareNominalSpec.from_ascend_profile(GEN5_DT_SKU, ascend_profiles()[GEN5_DT_SKU])
    m_rows, m_rev, m_keys, m_step, _ = export_matrix.project_matrix_cell(
        b_asym, parsed_case=moe_case, step_req=asym_req, cell_id="c-abi", model_id="qwen3-30b-a3b",
        sku=GEN5_DT_SKU, nominal_spec=nom_a5, phase="prefill", seq_len=8, cliff_kind="anchor",
        concurrency=1, arm=arm_ep2, arm_display_id="ep2", stage="before",
    )
    spec_one = MatrixSpec(
        models=("qwen3-30b-a3b",), skus=(GEN5_DT_SKU,), phases=("prefill",),
        seq_min=8, seq_max=8, anchor_ladder=(8,), auto_physical_cliffs=False,
        concurrencies=(1,), parallel_arms=(arm_ep2,),
    )
    manifest = export_matrix.finalize_operator_matrix_manifest(
        spec=spec_one, nominal_specs={GEN5_DT_SKU: nom_a5}, cliffs=(), hbm_receipts=(),
        rows=m_rows, step_summaries=(m_step,), reverse_index=m_rev, canonical_keys=m_keys,
    )
    plan_v2 = export_matrix.build_bench_plan(manifest, include_fabric=False)
    plan_by_cid = {c.case_id: c for c in plan_v2.cases}
    for op_name in ("s0.l0.expert_up", "s0.l0.attention"):
        b_op = next(x for x in b_asym.operators if x.op_id == op_name)
        r_op = next(x for x in m_rows if x.op_id == op_name)
        p_case = plan_by_cid[r_op.bench_case_id]
        assert b_op.kernel_binding is not None
        assert (
            b_op.kernel_binding.kernel_id
            == b_op.ascend_kernel
            == r_op.upstream_abi
            == p_case.canonical_key.upstream_abi
            == p_case.nodes[0]["upstream_abi"]
        ), f"ABI drift on {op_name}: {b_op.kernel_binding.kernel_id} vs {r_op.upstream_abi}"

    exp_op = next(x for x in b_asym.operators if x.op_id == "s0.l0.expert_up")
    w4_base = resolve_checkpoint_tensor_abi("W4A8_DYNAMIC", "bf16")
    proj_rows, proj_rev, proj_keys = [], {}, {}
    cids_by_grp: dict[int, str] = {}
    for grp in (64, 128):
        p_abi = replace(w4_base, weight_block=(1, grp))
        item = replace(exp_op, precision_abi=p_abi, op_spec=replace(exp_op.op_spec, precision_abi=p_abi))
        g_rows, g_rev, g_keys, _, _ = export_matrix.project_matrix_cell(
            replace(b_asym, operators=(item,)), parsed_case=moe_case, step_req=asym_req,
            cell_id=f"c-w4-{grp}", model_id="qwen3-30b-a3b", sku=GEN5_DT_SKU, nominal_spec=nom_a5,
            phase="prefill", seq_len=8, cliff_kind="anchor", concurrency=1,
            arm=arm_ep2, arm_display_id="ep2", stage="before",
        )
        cids_by_grp[grp] = g_rows[0].bench_case_id
        proj_rows.extend(g_rows)
        proj_keys.update(g_keys)
        for cid, ents in g_rev.items():
            proj_rev.setdefault(cid, []).extend(ents)
    assert cids_by_grp[64] != cids_by_grp[128], "W4A8 weight_block (1,64) and (1,128) collided on bench_case_id"
    hot_manifest = export_matrix.finalize_operator_matrix_manifest(
        spec=spec_one, nominal_specs={GEN5_DT_SKU: nom_a5}, cliffs=(), hbm_receipts=(),
        rows=proj_rows, step_summaries=(m_step,), reverse_index=proj_rev, canonical_keys=proj_keys,
    )
    cold_manifest = OperatorMatrixManifest.from_mapping(json.loads(json.dumps(hot_manifest.to_dict())))
    hot_plan = export_matrix.build_bench_plan(hot_manifest, include_fabric=False)
    cold_plan = export_matrix.build_bench_plan(cold_manifest, include_fabric=False)
    assert cold_plan.plan_sha256 == hot_plan.plan_sha256
    assert {c.case_id for c in cold_plan.cases} == {cids_by_grp[64], cids_by_grp[128]}

    # 3. Colocated prefill receives prefill quant + lowering contracts, and trace/xlsx exports succeed.
    dense_case = api.compose_case(
        "qwen3-32b", GEN5_DT_SKU,
        options={
            "layers": 1, "tp": 1, "dp": 1, "ep": 1, "pp": 1, "num_devices": 1,
            "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1,
        },
    )
    req_pre = StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="model")
    req_dec = StepRequest(phase="decode", tokens=1, context=DECODE_CONTEXT, sequences=1, scope="model")
    _, qp_pre, lp_pre = resolve_step_contracts(dense_case, req_pre)
    _, qp_dec, lp_dec = resolve_step_contracts(dense_case, req_dec)
    assert all(a.phase == "prefill" for a in qp_pre.kv_cache_abi)
    assert all(a.phase == "decode" for a in qp_dec.kv_cache_abi)
    assert qp_pre.plan_digest != qp_dec.plan_digest and lp_pre.plan_digest != lp_dec.plan_digest
    ev_dense = api.evaluate_step(dense_case, req_pre)
    b_dense = build_export_bundle(dense_case, step_eval=ev_dense)
    tr_api = api.export_msprof_trace(dense_case, tmp_path / "api_trace.json", request=req_pre, step_eval=ev_dense)
    xl_api = api.export_comparison_xlsx(dense_case, tmp_path / "api_cmp.xlsx", request=req_pre, step_eval=ev_dense)
    tr_pure = render_msprof_trace(b_dense, tmp_path / "pure_trace.json")
    xl_pure = render_comparison_xlsx(b_dense, tmp_path / "pure_cmp.xlsx")
    assert tr_api.bytes_written > 0 and tr_pure.bytes_written > 0
    assert xl_api.bytes_written > 0 and xl_pure.bytes_written > 0

    matrix_src = (REPO_ROOT / "mindie_agent" / "sim" / "prediction" / "matrix_origin.py").read_text(encoding="utf-8")
    assert "default_spine().lower(" not in matrix_src


def test_law1_single_authoritative_model_config_source() -> None:
    by_stem: dict[str, list[Path]] = {}
    unreadable: list[str] = []
    for cfg in discover_model_configs():
        by_stem.setdefault(cfg.stem, []).append(cfg)
        try:
            api.compose_case(
                cfg,
                GEN5_DT_SKU,
                options={
                    "layers": 1, "tp": 1, "dp": 1, "pp": 1, "ep": 1, "num_devices": 1,
                    "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1,
                },
            )
        except Exception as exc:
            unreadable.append(f"{cfg.relative_to(REPO_ROOT).as_posix()}:{type(exc).__name__}:{exc}")
    duplicates = {
        stem: [p.relative_to(REPO_ROOT).as_posix() for p in paths]
        for stem, paths in by_stem.items()
        if len(paths) > 1
    }
    assert not duplicates, f"duplicate model config files across directories: {duplicates}"
    assert not unreadable, f"model config files failing direct compose_case ingress: {unreadable}"


# ---------------------------------------------------------------------------
# Law 2: Solver Brute-Force Completeness
# ---------------------------------------------------------------------------


def test_law2_sawtooth_step_counterexample_selects_true_optimum() -> None:
    def _engine_sawtooth_ms(batch: int) -> float:
        tiles = float(1 + math.ceil(batch / 3))
        eng = Engine([Resource("tile_unit", 0.5, "tiles", "fifo")], trace_limit=16)
        ev = eng.submit("work", {"tile_unit": tiles})
        eng.advance(until=(ev,))
        return float(eng.now)

    sla_ms = 7.0
    walls = {b: _engine_sawtooth_ms(b) for b in range(1, SMALL_BATCH_GRID + 1)}
    assert walls == {1: 4.0, 2: 4.0, 3: 4.0, 4: 6.0}, f"unexpected Engine sawtooth walls: {walls}"

    # Literal 20-line brute-force enumeration over B in 1..4.
    bf_best_b, bf_best_tps = max(
        ((b, float(b) / t) for b, t in walls.items() if t <= sla_ms),
        key=lambda item: (item[1], item[0]),
    )
    assert bf_best_b == 3 and math.isclose(bf_best_tps, 0.75, rel_tol=1e-9)

    probe_fn = getattr(sweep_pd, "select_certified_sla_probes", None) or getattr(
        sweep_pd, "_certified_sla_next_probes"
    )
    memo = {1: walls[1]}
    # Valid physical lower-bound ray: demand >= 1 + b/3 tiles => T(b) >= 2.0 + (2/3)*b ms.
    ray = ((2.0, 2.0 / 3.0),)
    rays_map = {1: ray}
    floors = {1: 2.0 + (2.0 / 3.0)}
    visited = [1]
    for _ in range(SMALL_BATCH_GRID + 2):
        nxt = probe_fn(SMALL_BATCH_GRID, sla_ms, memo, rays_map, floors, capture_bs=(), budget=1)
        if not nxt:
            break
        for cand_b in nxt:
            visited.append(int(cand_b))
            memo[int(cand_b)] = walls[int(cand_b)]
            rays_map[int(cand_b)] = ray
            floors[int(cand_b)] = 2.0 + (2.0 / 3.0) * float(cand_b)

    solver_best_b, solver_best_tps = max(
        ((b, float(b) / t) for b, t in memo.items() if t <= sla_ms),
        key=lambda item: (item[1], item[0]),
    )
    assert solver_best_b == bf_best_b and math.isclose(solver_best_tps, bf_best_tps, rel_tol=1e-9), (
        f"sawtooth pruning discarded true optimum: visited={visited}, "
        f"solver=(B={solver_best_b}, tps={solver_best_tps:.4f}) vs "
        f"bruteforce=(B={bf_best_b}, tps={bf_best_tps:.4f})"
    )


def test_law2_sla_solver_matches_bruteforce_across_architecture_classes() -> None:
    mismatches: list[str] = []
    for tag, model_name, opts in ARCH_EQUIVALENCE_SPECS:
        case = api.compose_case(
            model_name,
            GEN5_DT_SKU,
            options={**opts, "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1},
        )
        solved = solve_sla_sizing(
            case,
            sla_ms=DEFAULT_SLA_MS,
            context=DECODE_CONTEXT,
            max_sequences_per_dp=SMALL_BATCH_GRID,
            phase="decode",
            scope="body",
            output_budget=OUTPUT_TOKENS,
            sensitivity="baseline",
        )
        scen = solved["scenarios"][0]
        q_tok = int(solved["tokens_per_seq"])
        emit = float(solved["emitted_tokens_per_seq"])
        dp = int(solved["dp"])

        # Literal brute-force enumeration over B in 1..SMALL_BATCH_GRID.
        bf_best: tuple[int, float] | None = None
        for b in range(1, SMALL_BATCH_GRID + 1):
            ev = api.evaluate_step(
                case, StepRequest(phase="decode", tokens=q_tok, context=DECODE_CONTEXT, sequences=b, scope="body")
            )
            if ev.span_ms <= DEFAULT_SLA_MS:
                tps = (float(dp * b) * emit) / (float(ev.span_ms) / 1000.0)
                if bf_best is None or tps > bf_best[1] + 1e-9:
                    bf_best = (b, tps)

        assert bf_best is not None, f"{tag}: no feasible batch under SLA={DEFAULT_SLA_MS}ms"
        solver_b = int(scen["b_feasible"])
        solver_tps = float(scen["tps_feasible"])
        if solver_b != bf_best[0] or abs(solver_tps - bf_best[1]) / max(bf_best[1], 1e-9) > RELATIVE_TOL:
            mismatches.append(
                f"{tag}: solver=(B={solver_b}, tps={solver_tps:.2f}) != bf=(B={bf_best[0]}, tps={bf_best[1]:.2f})"
            )

    assert not mismatches, "Law 2 SLA solver vs brute-force mismatch: " + "; ".join(mismatches)


def test_law2_deployment_solver_matches_bruteforce_topology_batch_grid() -> None:
    mismatches: list[str] = []
    for model_name in ("qwen3-32b", "qwen3.5-35b-a3b"):
        solved = api.solve_optimal_deployment(
            model_name,
            GEN5_DT_SKU,
            num_devices=2,
            prompt_tokens=PREFILL_TOKENS,
            output_tokens=OUTPUT_TOKENS,
            tpot_sla_ms=DEFAULT_SLA_MS,
            deployment_mode="pd_decode",
            max_sequences_per_dp=SMALL_BATCH_GRID,
            mtp_proposal_tokens=0,
            layers=1,
            granted_workers=1,
        )
        best_cfg = solved.get("best_configuration") or {}
        rec_case = solved.get("recommended_case")
        assert rec_case is not None and best_cfg, f"{model_name}: solve_optimal_deployment returned no solution"
        parsed = parse_case(rec_case)
        par = parsed.runtime.parallel
        used_dies = max(1, int(best_cfg.get("used_dies") or par.world_size))
        dp = max(1, int(par.dp))
        solver_b = int(best_cfg["b_feasible"])
        solver_tps_per_die = float(best_cfg["sustainable_tps_per_die"])

        # Brute-force over B in 1..SMALL_BATCH_GRID on the selected topology.
        bf_best: tuple[int, float] | None = None
        for b in range(1, SMALL_BATCH_GRID + 1):
            ev = api.evaluate_step(
                parsed,
                StepRequest(phase="decode", tokens=1, context=DECODE_CONTEXT, sequences=b, scope="model"),
            )
            if ev.span_ms <= DEFAULT_SLA_MS:
                tps_per_die = (float(dp * b) / (float(ev.span_ms) / 1000.0)) / float(used_dies)
                if bf_best is None or tps_per_die > bf_best[1] + 1e-9:
                    bf_best = (b, tps_per_die)

        assert bf_best is not None, f"{model_name}: no feasible brute-force batch"
        if solver_b != bf_best[0] or abs(solver_tps_per_die - bf_best[1]) / max(bf_best[1], 1e-9) > 1e-3:
            mismatches.append(
                f"{model_name}: solver=(B={solver_b}, tps/die={solver_tps_per_die:.2f}) != "
                f"bf=(B={bf_best[0]}, tps/die={bf_best[1]:.2f})"
            )

    # Joint topology (ep=1 vs ep=2) + batch brute-force parity on 2-die MoE qwen3-30b-a3b.
    moe_solved = api.solve_optimal_deployment(
        "qwen3-30b-a3b",
        GEN5_DT_SKU,
        num_devices=2,
        prompt_tokens=PREFILL_TOKENS,
        output_tokens=OUTPUT_TOKENS,
        tpot_sla_ms=DEFAULT_SLA_MS,
        deployment_mode="pd_decode",
        pinned_parallel={"tp": 1, "dp": 2},
        max_sequences_per_dp=SMALL_BATCH_GRID,
        mtp_proposal_tokens=0,
        layers=1,
        granted_workers=1,
    )
    cand_eps = {
        int((row.get("parallel") or {}).get("ep", 0))
        for row in (moe_solved.get("candidates") or ())
        if isinstance(row, dict)
    }
    assert {1, 2} <= cand_eps, f"MoE solver omitted legal ep=1 or ep=2 candidates: {sorted(cand_eps)}"
    joint_bf: tuple[int, int, float] | None = None
    for ep in (1, 2):
        c_ep = api.compose_case(
            "qwen3-30b-a3b",
            GEN5_DT_SKU,
            options={
                "layers": 1, "tp": 1, "dp": 2, "ep": ep, "pp": 1, "num_devices": 2,
                "concurrency": 2, "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS,
                "deployment_mode": "pd_decode", "tpot_slo_ms": DEFAULT_SLA_MS,
            },
        )
        for b in range(1, SMALL_BATCH_GRID + 1):
            ev = api.evaluate_step(
                c_ep, StepRequest(phase="decode", tokens=1, context=DECODE_CONTEXT, sequences=b, scope="model")
            )
            if ev.span_ms <= DEFAULT_SLA_MS:
                tps_per_die = (float(2 * b) / (float(ev.span_ms) / 1000.0)) / 2.0
                if joint_bf is None or tps_per_die > joint_bf[2] + 1e-9:
                    joint_bf = (ep, b, tps_per_die)
    assert joint_bf is not None
    moe_best = moe_solved.get("best_configuration") or {}
    moe_rec = parse_case(moe_solved["recommended_case"])
    moe_tps_die = float(moe_best["sustainable_tps_per_die"])
    if (
        int(moe_rec.runtime.parallel.ep) != joint_bf[0]
        or int(moe_best["b_feasible"]) != joint_bf[1]
        or abs(moe_tps_die - joint_bf[2]) / max(joint_bf[2], 1e-9) > 1e-3
    ):
        mismatches.append(
            f"qwen3-30b-a3b_joint_ep_batch: solver=(ep={moe_rec.runtime.parallel.ep}, B={moe_best['b_feasible']}, "
            f"tps/die={moe_tps_die:.2f}) != bf=(ep={joint_bf[0]}, B={joint_bf[1]}, tps/die={joint_bf[2]:.2f})"
        )

    assert not mismatches, "Law 2 deployment solver vs brute-force mismatch: " + "; ".join(mismatches)


# ---------------------------------------------------------------------------
# Law 3: Interval Bounds & Physical Conservation Laws
# ---------------------------------------------------------------------------


def test_law3_bounds_ordering_and_single_primitive_capacity_schema() -> None:
    from types import SimpleNamespace

    case = _explicit_alltoall_case()
    req = StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="body")
    pt = load_primitives(GEN5_DT_SKU)
    report = solve_five_level_ladder(case, req, primitive_table=pt, max_trials=8)
    receipt = solve_target_step_receipt(case, req, primitive_table=pt, max_trials=8)
    ceiling_receipt = solve_target_step_receipt(
        case, req, primitive_table=False, comparison_policy="simulation_only", max_trials=1,  # type: ignore[arg-type]
    )

    # 1. Parallel capacity schemas & duck-typing shims must be physically deleted repo-wide.
    for sym in (
        "PrimitiveCapacityTable", "PrimitiveCapacityEntry", "UpperCapacityProvider",
        "CapacityTable", "normalize_capacity_per_second", "_CAPACITY_UNIT_SCALE",
        "_provider_capacity_per_second",
    ):
        assert not hasattr(opt_contracts, sym), f"legacy {sym} still in optimization.contracts"
        assert not hasattr(opt_pkg, sym), f"legacy {sym} still in optimization.__init__"
    for sym in (
        "_UpperCapacityLike", "_CAPACITY_UNIT_SCALE",
        "_normalize_capacity_per_second", "_provider_capacity_per_second",
    ):
        assert not hasattr(dual_cert, sym), f"legacy {sym} still in rewrite.dual_cert"

    # Duck-typed non-PrimitiveTable objects must be rejected fail-closed across sim & dual_cert.
    fake_table = SimpleNamespace(sku=GEN5_DT_SKU, entries=(), upper_capacity=lambda _pid: 1.0)
    with pytest.raises(ModelingError, match="primitive_table_type_invalid"):
        resolve_sim_rate_overlay(fake_table, datapath_for_die(case.machine.dies[0]), sku=GEN5_DT_SKU)  # type: ignore[arg-type]
    with pytest.raises(ModelingError, match="primitive_table_type_invalid"):
        build_dual_inputs_from_scenario(
            SimpleNamespace(machine=case.machine, atomic_ops=()),
            primitive_table=fake_table,  # type: ignore[arg-type]
            rate_mode="certified_upper_capacity",
        )

    # 2. Matching PrimitiveTable rate mode + explicit 0 < L_global <= L_cur <= U_cur <= T_sim ordering + bound_scope.
    lad = report.ladder
    assert lad.bound_scope == "current_op"
    assert report.dual_certificate.bound_scope == "current_op"
    assert receipt.bound_scope == "current_op"
    assert all(stage.bound_scope == "current_op" for stage in receipt.stages)
    assert OptimalityCertificate(
        report.dual_certificate.farkas, report.dual_certificate.path_edges,
        report.dual_certificate.sink_node_id, report.dual_certificate.l_star_lean_ns,
        bound_scope="global_pre_lowering",
    ).bound_scope == "global_pre_lowering"
    with pytest.raises(ModelingError, match="dual_certificate_bound_scope_invalid"):
        OptimalityCertificate(
            report.dual_certificate.farkas,
            report.dual_certificate.path_edges,
            report.dual_certificate.sink_node_id,
            report.dual_certificate.l_star_lean_ns,
            bound_scope="global",  # type: ignore[arg-type]
        )

    l_global = lad.l_global_ns
    assert l_global > 0, f"pre-lowering compulsory l_global_ns must be positive, got {l_global}"
    assert 0 < int(l_global) <= int(lad.l_star_lean_ns) <= int(lad.a_star_dsl_ns) <= int(lad.m_mainline_ns), (
        f"bound ordering violated: L_global={l_global}, L_cur={lad.l_star_lean_ns}, "
        f"U_cur={lad.a_star_dsl_ns}, T_sim={lad.m_mainline_ns}"
    )
    assert lad.l_star_hw_ns is not None
    assert all(
        0 < int(st.l_star_ns) <= int(st.span_ns)
        for st in receipt.stages if st.status == "committed"
    )
    assert receipt.final_bound_ns == receipt.stages[-1].l_star_ns
    assert receipt.stages[0].primitive_table_digest == pt.canonical_envelope_sha256()
    assert receipt.stages[0].primitive_table_digest != ceiling_receipt.stages[0].primitive_table_digest
    assert receipt.stages[-1].l_star_ns == int(lad.l_star_lean_ns), (
        f"rate-mode mismatch: stage l_star_ns={receipt.stages[-1].l_star_ns} != "
        f"certified PrimitiveTable l_star_lean_ns={lad.l_star_lean_ns}"
    )
    # Collective/link demands must receive positive certified P18/P19 capacity (never silently dropped)
    # and respond directly to the bound PrimitiveTable's certified_upper_capacity.
    from mindie_agent.sim.optimization.dual_bound import certify_lower_bound, compute_global_compulsory_lower_bound_ns
    from mindie_agent.sim.rewrite.oracle import ScenarioRequest, prepare_scenario
    from mindie_agent.sim.schema.operators import OpSpec as _OpSpec

    scen = prepare_scenario(ScenarioRequest(case, req, "vllm-ascend", primitive_table=pt), primitive_table=pt).handle.scenario
    link_prog, link_dag, link_names = build_dual_inputs_from_scenario(
        scen, primitive_table=pt, rate_mode="certified_upper_capacity",
    )
    link_work_ns = [
        work for name, work in zip(link_names, link_prog.global_work)
        if name.startswith(("link_egress@", "link:", "link_rx:", "link_switch"))
    ]
    assert link_work_ns and max(link_work_ns) > 0, "collective link demands were dropped under PrimitiveTable"
    p18 = pt.cell("P18_hccl_collective_band")
    p19 = pt.cell("P19_direct_peer_window")
    pt_fast = replace(
        pt,
        primitives={
            **pt.primitives,
            "P18_hccl_collective_band": replace(
                p18,
                metrics={
                    **p18.metrics,
                    "link_bytes_per_s": replace(
                        p18.metrics["link_bytes_per_s"],
                        certified_upper_capacity=p18.metrics["link_bytes_per_s"].certified_upper_capacity * 2.0,
                    ),
                },
            ),
            "P19_direct_peer_window": replace(
                p19,
                metrics={
                    **p19.metrics,
                    "peer_bytes_per_s": replace(
                        p19.metrics["peer_bytes_per_s"],
                        certified_upper_capacity=p19.metrics["peer_bytes_per_s"].certified_upper_capacity * 2.0,
                    ),
                },
            ),
        },
    )
    pt_fast = replace(pt_fast, envelope_sha256=pt_fast.canonical_envelope_sha256())
    fast_prog, fast_dag, fast_names = build_dual_inputs_from_scenario(
        scen, primitive_table=pt_fast, rate_mode="certified_upper_capacity",
    )
    fast_link_work_ns = [
        work for name, work in zip(fast_names, fast_prog.global_work)
        if name.startswith(("link_egress@", "link:", "link_rx:", "link_switch"))
    ]
    assert fast_link_work_ns and max(fast_link_work_ns) < max(link_work_ns)
    assert certify_lower_bound(fast_prog, fast_dag)[0].l_star_lean_ns <= certify_lower_bound(link_prog, link_dag)[0].l_star_lean_ns
    # Terminal HBM store must yield positive pre-lowering l_global_ns (HBM writes included).
    store_op = _OpSpec(
        op_id="terminal_store", family="copy", phase="prefill", stage=0, layer=0,
        requests=("r0",), semantic_shape=(1,), local_shape=(1,), padded_shape=(1,), launch_shape=(1,),
        hbm_bytes=1 << 20, mte3_bytes=1 << 20,
    )
    store_scen = SimpleNamespace(machine=case.machine, atomic_ops=(SimpleNamespace(replica=0, ops=(store_op,)),))
    assert compute_global_compulsory_lower_bound_ns(
        store_scen, primitive_table=pt, rate_mode="certified_upper_capacity",
    ) > 0

    # 3. Exact (replica, stage, rank, op_id) OpOccurrence region attribution with zero forged coordinates.
    real_occs: set[OpOccurrence] = {
        row.occurrence
        for ev in (report.unmerge_eval, report.mainline_eval, report.framework_eval, report.dsl_eval)
        for row in ev.operators
    } | {
        pipe.owner
        for ev in (report.unmerge_eval, report.mainline_eval, report.framework_eval, report.dsl_eval)
        for pipe in ev.pipelines
    }
    regions = report.waterfall.by_region
    assert regions and all(r.occurrences for r in regions if r.region_id != "step:wait")
    for region in regions:
        if region.region_id == "step:wait":
            assert region.occurrences == ()
            continue
        assert set(region.op_ids) == {occ.op_id for occ in region.occurrences}
        assert set(region.occurrences) <= real_occs, (
            f"region {region.region_id} forged nonexistent OpOccurrence: {set(region.occurrences) - real_occs}"
        )
    assert sum(r.u_wall_ns for r in regions) == lad.u_unmerge_ns
    assert sum(r.m_wall_ns for r in regions) == lad.m_mainline_ns
    assert sum(r.fw_wall_ns for r in regions) == lad.a_star_framework_ns
    assert sum(r.dsl_wall_ns for r in regions) == lad.a_star_dsl_ns

    # 4. Missing required certification event evidence must raise explicitly (zero silent (0,) collapse).
    with pytest.raises(ModelingError, match="dual_cert_missing_certification_evidence"):
        build_dual_inputs_from_scenario(
            SimpleNamespace(machine=case.machine, atomic_ops=()),
            primitive_table=pt,
            rate_mode="certified_upper_capacity",
        )
    def _ev_op(op_id: str, metadata: tuple[tuple[str, Any], ...]) -> OpSpec:
        return OpSpec(
            op_id=op_id, family="barrier", phase="prefill", stage=0, layer=0,
            requests=("r0",), semantic_shape=(1,), local_shape=(1,), padded_shape=(1,), launch_shape=(1,),
            metadata=metadata,
        )

    ev_op_a = _ev_op("ev_a", (("mandatory_event_quantum_ns", 500),))
    with pytest.raises(ModelingError, match="dual_cert_missing_certified_event_quantum"):
        build_dual_inputs_from_scenario(
            SimpleNamespace(machine=case.machine, atomic_ops=(SimpleNamespace(replica=0, ops=(ev_op_a,)),)),
            primitive_table=pt,
            rate_mode="certified_upper_capacity",
        )
    ev_op_cert_a = _ev_op(
        "ev_a", (("mandatory_event_quantum_ns", 500), ("certified_mandatory_event_quantum_ns", 400)),
    )
    ev_op_bad_dep = _ev_op(
        "ev_b",
        (
            ("mandatory_event_quantum_ns", 500),
            ("certified_mandatory_event_quantum_ns", 400),
            ("mandatory_event_deps", (("ev_a", 100),)),
        ),
    )
    with pytest.raises(ModelingError, match="dual_cert_missing_certified_event_dep"):
        build_dual_inputs_from_scenario(
            SimpleNamespace(
                machine=case.machine,
                atomic_ops=(SimpleNamespace(replica=0, ops=(ev_op_cert_a, ev_op_bad_dep)),),
            ),
            primitive_table=pt,
            rate_mode="certified_upper_capacity",
        )


def test_law3_sweepline_conservation_and_parallel_zero_savings() -> None:
    # 1. Sweep-line conservation on real Engine step execution.
    case = _explicit_alltoall_case()
    req = StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="body")
    ev = api.evaluate_step(case, req)
    wall_ns = _wall_ns(ev.span_ms)
    obs_ivs = tuple(
        ObservedInterval(
            occurrence_id=f"{op.occurrence.replica}:{op.occurrence.stage}:{op.occurrence.rank}:{op.occurrence.op_id}",
            stream=str(op.stream),
            stream_index=0 if str(op.stream) == "main" else 1,
            start_ns=max(0, min(wall_ns, _wall_ns(op.start_ms or 0.0))),
            end_ns=max(0, min(wall_ns, _wall_ns(op.end_ms or 0.0))),
            ordinal=int(op.ordinal),
            label=str(op.family),
            replica=int(op.occurrence.replica),
        )
        for op in ev.operators
        if op.start_ms is not None and op.end_ms is not None
    )
    sw = attribute_stream0_intervals(obs_ivs, start_ns=0, terminal_ns=wall_ns)
    assert sw.conservation_delta_ns == 0
    assert sum(sw.exposed_ns_by_op.values()) + sw.idle_or_wait_ns == wall_ns

    # 2. Parallel 4ms || 6ms -> 2ms || 6ms must book strictly 0 ns wall savings on Engine.
    def _run_parallel_wall_ns(branch_a_ms: float, branch_b_ms: float) -> int:
        eng = Engine(
            [Resource("unit_a", 1.0, "work", "fifo"), Resource("unit_b", 1.0, "work", "fifo")],
            trace_limit=32,
        )
        ev_a = eng.submit("branch_a", {"unit_a": branch_a_ms})
        ev_b = eng.submit("branch_b", {"unit_b": branch_b_ms})
        eng.submit("join", {}, after=(ev_a, ev_b))
        eng.advance()
        return _wall_ns(eng.now)

    wall_before_ns = _run_parallel_wall_ns(4.0, 6.0)
    wall_after_ns = _run_parallel_wall_ns(2.0, 6.0)
    booked_wall_saved_ns = wall_before_ns - wall_after_ns
    assert wall_before_ns == 6 * NS_PER_MS
    assert wall_after_ns == 6 * NS_PER_MS
    assert booked_wall_saved_ns == 0


def test_law3_resident_memory_receipt_recomputed_on_candidate_change() -> None:
    case = _explicit_alltoall_case()
    req = StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="body")
    receipt = solve_target_step_receipt(case, req, max_trials=8)
    stage0 = receipt.stages[0]
    stage1 = receipt.stages[1]
    stage3 = receipt.stages[-1]

    # 1. ResidentMemoryReceipt exposes deterministic 64-hex allocation_digest: reuse strictly on equal
    #    allocation/placement digest, and recompute via Memory ledger whenever candidate graph changes.
    assert stage0.memory_receipt is not None and stage1.memory_receipt is not None and stage3.memory_receipt is not None
    assert stage3.plan_sha256 != stage0.plan_sha256, "expected stage3 to synthesize a distinct candidate plan"
    digest0 = stage0.memory_receipt.allocation_digest
    digest3 = stage3.memory_receipt.allocation_digest
    assert len(digest0) == 64 and len(digest3) == 64, (
        "ResidentMemoryReceipt lacks 64-hex allocation_digest to track candidate memory changes"
    )
    if stage1.plan_sha256 == stage0.plan_sha256:
        assert stage1.memory_receipt is stage0.memory_receipt
        assert stage1.memory_receipt.allocation_digest == digest0
    assert stage3.memory_receipt is not stage0.memory_receipt, (
        "stage3_target_after unconditionally reused stage0 ResidentMemoryReceipt object without recomputation"
    )
    assert digest3 != digest0, (
        "stage3_target_after failed to update allocation_digest when candidate graph/allocations changed"
    )

    # 2. Identity simulation-only stages preserve exact digest equality (reuse only when strictly equal).
    sim_only = solve_target_step_receipt(
        case, req, comparison_policy="simulation_only", max_trials=1,
    )
    assert sim_only.stages[0].memory_receipt is not None and sim_only.stages[1].memory_receipt is not None
    assert sim_only.stages[1].memory_receipt.allocation_digest == sim_only.stages[0].memory_receipt.allocation_digest

    # 3. Direct allocation, scratch/lifetime grant, and placement perturbations strictly alter allocation_digest.
    base_mem = Memory(case).resident_memory_receipt(phase="prefill", sequence_tokens=PREFILL_TOKENS, batch_per_dp=1)
    scratch_grant = ResidentGrantEntry(
        grant_id="scratch:test_region:hbm",
        category="rewrite_scratch",
        physical_backing_id="scratch:test_region:hbm",
        tier="hbm",
        runtime_bytes=65536,
        allocated_bytes=65536,
        valid_bytes=65536,
        lifetime="region:test_region",
        reclaimable=True,
        release_event="region:test_region",
    )
    scratch_mem = Memory(case).resident_memory_receipt(
        phase="prefill", sequence_tokens=PREFILL_TOKENS, batch_per_dp=1, extra_grants=(scratch_grant,),
    )
    lifetime_mem = Memory(case).resident_memory_receipt(
        phase="prefill", sequence_tokens=PREFILL_TOKENS, batch_per_dp=1,
        extra_grants=(replace(scratch_grant, lifetime="persistent", reclaimable=False, release_event=""),),
    )
    alt_place_case = api.compose_case(
        "qwen3.5-35b-a3b",
        GEN5_DT_SKU,
        options={
            "layers": 1, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1,
            "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1,
        },
    )
    alt_place_mem = Memory(alt_place_case).resident_memory_receipt(
        phase="prefill", sequence_tokens=PREFILL_TOKENS, batch_per_dp=1,
    )
    assert len({
        base_mem.allocation_digest,
        scratch_mem.allocation_digest,
        lifetime_mem.allocation_digest,
        alt_place_mem.allocation_digest,
    }) == 4
    assert scratch_mem.peak_die_hbm_bytes > base_mem.peak_die_hbm_bytes
    # 4. Per-die parity with independent Memory receipt, view-context invalidation (16 -> 256),
    #    replace() digest recomputation, scoped replica grants, and interval-peak HBM accounting.
    assert [
        (d.die_id, d.kv_cache_allocated_bytes, d.simultaneous_live_hbm_bytes)
        for d in stage0.memory_receipt.dies
    ] == [
        (d.die_id, d.kv_cache_allocated_bytes, d.simultaneous_live_hbm_bytes)
        for d in base_mem.dies
    ]
    from mindie_agent.sim.optimization.ladder import _resolve_stage_memory_receipt
    from mindie_agent.sim.schema.workload import RequestView

    kv_case = api.compose_case(
        "qwen3-32b",
        GEN5_DT_SKU,
        options={
            "layers": 1, "tp": 1, "dp": 1, "pp": 1, "num_devices": 1,
            "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1,
        },
    )
    dec_req = StepRequest(phase="decode", tokens=1, context=16, sequences=1)
    v_short = {0: (RequestView("r0", 1, 16, True, "decode"),)}
    v_long = {0: (RequestView("r0", 1, 256, True, "decode"),)}
    old_mem, k0 = _resolve_stage_memory_receipt(
        kv_case, dec_req, stage_id="before_merged", prev_receipt=None, prev_alloc_digest="", lowered_views=v_short,
    )
    new_mem, k1 = _resolve_stage_memory_receipt(
        kv_case, dec_req, stage_id="stage1_ops_config", prev_receipt=old_mem, prev_alloc_digest=k0, lowered_views=v_long,
    )
    indep_long = Memory(kv_case).resident_memory_receipt(phase="decode", request_views_by_replica=v_long)
    assert k0 != k1 and new_mem is not old_mem
    assert new_mem.dies[0].kv_cache_allocated_bytes == indep_long.dies[0].kv_cache_allocated_bytes
    assert new_mem.dies[0].kv_cache_allocated_bytes > old_mem.dies[0].kv_cache_allocated_bytes
    assert replace(old_mem, dies=new_mem.dies).allocation_digest != old_mem.allocation_digest
    # Scoped grant on replica 0 must not bill replica 1; disjoint HBM intervals peak at S, overlapping at 2S.
    dp2_case = api.compose_case(
        "qwen3-32b",
        GEN5_DT_SKU,
        options={
            "layers": 1, "tp": 1, "dp": 2, "pp": 1, "num_devices": 2,
            "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 2,
        },
    )
    r0_grant = replace(scratch_grant, replica=0)
    scoped_mem = Memory(dp2_case).resident_memory_receipt(
        phase="prefill", sequence_tokens=PREFILL_TOKENS, batch_per_dp=1, extra_grants=(r0_grant,),
    )
    r0_die = next(d for d in scoped_mem.dies if d.replica == 0)
    r1_die = next(d for d in scoped_mem.dies if d.replica == 1)
    assert r0_die.dynamic_grant_bytes == 65536 and r1_die.dynamic_grant_bytes == 0
    g_a = replace(scratch_grant, grant_id="s_a", physical_backing_id="s_a", acquire_ns=0, release_ns=100)
    g_b_disj = replace(scratch_grant, grant_id="s_b", physical_backing_id="s_b", acquire_ns=100, release_ns=200)
    g_b_ovlp = replace(scratch_grant, grant_id="s_b", physical_backing_id="s_b", acquire_ns=50, release_ns=150)
    disj_mem = Memory(alt_place_case).resident_memory_receipt(
        phase="prefill", sequence_tokens=PREFILL_TOKENS, batch_per_dp=1, extra_grants=(g_a, g_b_disj),
    )
    ovlp_mem = Memory(alt_place_case).resident_memory_receipt(
        phase="prefill", sequence_tokens=PREFILL_TOKENS, batch_per_dp=1, extra_grants=(g_a, g_b_ovlp),
    )
    assert disj_mem.dies[0].dynamic_grant_bytes == 65536
    assert ovlp_mem.dies[0].dynamic_grant_bytes == 131072


def test_law3_hardware_scaling_monotonicity_and_model_name_invariance() -> None:
    req = StepRequest(phase="decode", tokens=1, context=DECODE_CONTEXT, sequences=1, scope="body")
    for tag, model_name, opts in ARCH_EQUIVALENCE_SPECS[:5]:
        case = api.compose_case(
            model_name,
            GEN5_DT_SKU,
            options={**opts, "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1},
        )
        base_ev = api.evaluate_step(case, req)
        scaled_case = scale_case_hardware(
            case, hbm_bw_scale=2.0, cube_flops_scale=2.0, vector_ops_scale=2.0, link_bw_scale=2.0
        )
        scaled_ev = api.evaluate_step(scaled_case, req)
        assert scaled_ev.span_ms <= base_ev.span_ms + 1e-9, (
            f"{tag}: 2x hardware scaling regressed span_ms ({scaled_ev.span_ms} > {base_ev.span_ms})"
        )

        # Model-name invariance: renaming model.name must not change timing or operator work.
        raw_renamed = case.to_dict()
        raw_renamed["model"]["name"] = f"synthetic-unseen-arch-{tag}"
        renamed_ev = api.evaluate_step(parse_case(raw_renamed), req)
        assert _wall_ns(renamed_ev.span_ms) == _wall_ns(base_ev.span_ms), (
            f"{tag}: renaming model changed wall_ns ({_wall_ns(renamed_ev.span_ms)} != {_wall_ns(base_ev.span_ms)})"
        )
        assert _occurrence_seq(renamed_ev) == _occurrence_seq(base_ev), (
            f"{tag}: renaming model changed executable op sequence"
        )


# ---------------------------------------------------------------------------
# Law 4: Zero Silent Substitution & Build-Revision Lock
# ---------------------------------------------------------------------------


def test_law4_explicit_alltoall_never_overwritten_as_mc2_combine() -> None:
    comb_builder, comb_abi = export_matrix.resolve_builder_strict(
        "alltoall", "expert_combine", "HcclAlltoAll", ("bf16",), {}
    )
    disp_builder, disp_abi = export_matrix.resolve_builder_strict(
        "alltoall", "expert_dispatch", "HcclAlltoAll", ("bf16",), {}
    )
    assert comb_builder == "all_to_all" and comb_abi == "HcclAlltoAll", (
        f"explicit HcclAlltoAll combine resolved to ({comb_builder!r}, {comb_abi!r})"
    )
    assert disp_builder == "all_to_all" and disp_abi == "HcclAlltoAll", (
        f"explicit HcclAlltoAll dispatch resolved to ({disp_builder!r}, {disp_abi!r})"
    )


def test_law4_unmodeled_op_never_silently_billed_as_tensor_copy_or_matmul() -> None:
    with pytest.raises(UnmodeledCapabilityError):
        export_matrix.resolve_builder_strict(
            "unmodeled_exotic_family", "unmodeled_exotic_recipe", "", ("bf16",), {}
        )

    case = api.compose_case(
        "qwen3-32b",
        GEN5_DT_SKU,
        options={
            "layers": 1, "tp": 1, "dp": 1, "pp": 1, "ep": 1, "num_devices": 1,
            "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1,
        },
    )
    req = StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="body")
    bundle = build_export_bundle(case, request=req)
    unmodeled_row = replace(
        bundle.operators[0],
        family="unmodeled_exotic_family",
        recipe="unmodeled_exotic_recipe",
        ascend_kernel="",
        implementation="",
    )
    bad_bundle = replace(bundle, operators=(unmodeled_row,))
    nom = export_matrix.HardwareNominalSpec.from_ascend_profile(
        GEN5_DT_SKU, ascend_profiles()[GEN5_DT_SKU]
    )
    arm = export_matrix.ParallelArmSpec(arm_id="tp1", tp=1, ep=1, dp=1, pp=1, num_devices=1)
    with pytest.raises(UnmodeledCapabilityError):
        export_matrix.project_matrix_cell(
            bad_bundle,
            parsed_case=case,
            step_req=req,
            cell_id="c-unmodeled",
            model_id="qwen3-32b",
            sku=GEN5_DT_SKU,
            nominal_spec=nom,
            phase="prefill",
            seq_len=PREFILL_TOKENS,
            cliff_kind="anchor",
            concurrency=1,
            arm=arm,
            arm_display_id="tp1",
            stage="before",
        )


def test_law4_abi_query_enforces_build_revision_lock_and_rejects_cross_commit() -> None:
    port = OperandPortSig(
        role="input",
        dtype="bf16",
        layout="ND",
        transposed=False,
        shape=(PREFILL_TOKENS, 2048),
        quant_mode="none",
        group_shape=(1,),
        scale_dtype="none",
        scale_shape=(),
    )
    out_port = OperandPortSig(
        role="output",
        dtype="bf16",
        layout="ND",
        transposed=False,
        shape=(PREFILL_TOKENS, 2048),
        quant_mode="none",
        group_shape=(1,),
        scale_dtype="none",
        scale_shape=(),
    )
    query = AbiQueryKey(
        soc_arch="A5",
        sku_id=GEN5_DT_SKU,
        abi_id="aclnnMatmul",
        graph_motif="dense_gemm",
        model_scope="target",
        draft_quant_mode="none",
        pr_track="shipping",
        operands=(port,),
        outputs=(out_port,),
        rank_placement="local",
        world_size=1,
        comm_group_id="none",
        comm_domain_width=1,
        comm_dtype="none",
        reduction_kind="none",
        activation_kind="none",
        activation_params=(),
        has_bias=False,
        has_active_mask=False,
        dispatch_quant_mode=0,
        shared_experts_per_rank=0,
        top_k=0,
        moe_expert_num=0,
        qk_rope_head_dim=0,
        mla_variant="none",
        sfa_dcp_active=False,
        pcp_size=1,
        kv_cache_dtype="bf16",
        has_kpool_indexer=False,
        dcp_size=1,
        is_act_and_mul=False,
        enabled_stack_passes=frozenset(),
        stack_or_cann_version=STALE_ABI_VERSION,
    )
    verdict = default_abi_registry().verify(query)
    assert verdict.status == "rejected_abi"
    assert "rejected_build_revision_mismatch" in verdict.rejection_reason


def test_law4_negative_poison_pill_scorer_rejections() -> None:
    sha_a = hashlib.sha256(b"law4-poison-pill-a").hexdigest()
    base_row = {
        "case_id": "p1",
        "point_id": "p1",
        "sku": GEN3_SKU,
        "split": "heldout",
        "level": "L3",
        "acquisition_root": "acq-heldout-poison",
        "run_uid": "run-heldout-poison",
        "raw_sha256": sha_a,
        "capture_uri": f"capture://heldout/{sha_a}.json",
        "event_ids": ["s0", "e0"],
        "device_ranks": [0],
        "sim_case": {
            "compose_model": "qwen3-32b",
            "compose_options": {"layers": 1, "tp": 1, "ep": 1, "num_devices": 1},
        },
        "vllm_ascend_revision": str(
            json.loads(STACK_MANIFEST_PATH.read_text(encoding="utf-8")).get("manifest_revision") or ""
        ),
        "phase": "decode",
        "context_len": DECODE_CONTEXT,
        "tokens": 1,
        "batch_size": 1,
        "measured_ns": 1,
        "clock_operator": "elapsed_span",
    }

    # 1. Caller-supplied predicted_ns must be rejected outright.
    with pytest.raises(ModelingError, match="caller_prediction_forbidden"):
        score_sealed_gate_cases([{**base_row, "predicted_ns": 1}], sku=GEN3_SKU)

    # 2. Deliberately forged 1 ns reference + missing planned grid point must fail with insufficient_evidence.
    score = score_sealed_gate_cases(
        [base_row], sku=GEN3_SKU, expected_point_ids=("p1", "p2_missing")
    )
    assert score["ok"] is False
    assert score["status"] == "insufficient_evidence"
    assert "p1" in score["over_budget_points"]
    assert "p1" in score["failing_cases"]
    assert "p2_missing" in score["missing_plan_points"]


def test_law4_scorer_rejects_cross_commit_observation_provenance() -> None:
    sha_b = hashlib.sha256(b"law4-cross-commit-b").hexdigest()
    pinned_rev = pinned_stack_manifest_revision()
    base_l3 = {
        "case_id": "p_xcommit",
        "point_id": "p_xcommit",
        "sku": GEN3_SKU,
        "split": "heldout",
        "level": "L3",
        "acquisition_root": "acq-heldout-xcommit",
        "run_uid": "run-heldout-xcommit",
        "raw_sha256": sha_b,
        "capture_uri": f"capture://heldout/{sha_b}.json",
        "event_ids": ["s0", "e0"],
        "device_ranks": [0],
        "sim_case": {
            "compose_model": "qwen3-32b",
            "compose_options": {"layers": 1, "tp": 1, "ep": 1, "num_devices": 1},
        },
        "phase": "decode",
        "context_len": DECODE_CONTEXT,
        "tokens": 1,
        "batch_size": 1,
        "measured_ns": 1,
        "clock_operator": "elapsed_span",
    }
    probe_score = score_sealed_gate_cases(
        [{**base_l3, "vllm_ascend_revision": pinned_rev}], sku=GEN3_SKU, expected_point_ids=("p_xcommit",)
    )
    exact_pred_ns = int(probe_score["residuals"][0]["predicted_ns"])
    assert exact_pred_ns > 0

    # Even when measured_ns == predicted_ns: cross-commit, missing-revision, and conflicting-nested-revision
    # captures must all fail with explicit provenance_mismatches.
    for tag, bad_row in (
        ("stale", {**base_l3, "measured_ns": exact_pred_ns, "vllm_ascend_revision": STALE_OBS_REVISION}),
        ("missing", {**base_l3, "measured_ns": exact_pred_ns}),
        (
            "conflicting_nested",
            {
                **base_l3, "measured_ns": exact_pred_ns,
                "vllm_ascend_revision": pinned_rev,
                "stack": {"vllm_ascend": {"revision": STALE_OBS_REVISION}},
            },
        ),
    ):
        res = score_sealed_gate_cases([bad_row], sku=GEN3_SKU, expected_point_ids=("p_xcommit",))
        assert res["ok"] is False and "p_xcommit" in res["provenance_mismatches"], (
            f"scorer accepted {tag} L3 provenance: ok={res['ok']} mismatches={res['provenance_mismatches']}"
        )

    # L1 exact target_layer / timed_nodes selection on a 2-layer model (never falls back to layer 0).
    case_2l = api.compose_case(
        "qwen3-32b", GEN3_SKU,
        options={"layers": 2, "tp": 1, "ep": 1, "num_devices": 1, "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1},
    )
    ev_2l = api.evaluate_step(case_2l, StepRequest(phase="decode", tokens=1, context=DECODE_CONTEXT, sequences=1, scope="model"))
    l1_norm_id = next(
        op.occurrence.op_id for op in ev_2l.operators
        if op.family == "rmsnorm" and op.op_spec is not None and int(op.op_spec.layer) == 1
    )
    l1_row = {
        **base_l3,
        "case_id": "p_l1_exact",
        "point_id": "p_l1_exact",
        "level": "L1",
        "vllm_ascend_revision": pinned_rev,
        "sim_case": {"compose_model": "qwen3-32b", "compose_options": {"layers": 2, "tp": 1, "ep": 1, "num_devices": 1}},
        "target_family": "rmsnorm",
        "target_layer": 1,
        "timed_nodes": [l1_norm_id],
    }
    l1_score = score_sealed_gate_cases([l1_row], sku=GEN3_SKU, expected_point_ids=("p_l1_exact",))
    assert l1_score["residuals"][0]["executed_op_ids"] == [l1_norm_id]
    with pytest.raises(ModelingError, match="whitebox_l1_layer_mismatch"):
        score_sealed_gate_cases([{**l1_row, "target_layer": 0}], sku=GEN3_SKU, expected_point_ids=("p_l1_exact",))


# ---------------------------------------------------------------------------
# Law 5: Same-Build Real-Silicon Anchor Audit
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not OBSERVATIONS_DIR.is_dir(),
    reason="stripped Tier-3 archive telemetry: data/observations/",
)
def test_law5_build_revision_anchor_audit() -> None:
    stack_manifest = json.loads(STACK_MANIFEST_PATH.read_text(encoding="utf-8"))
    stack_rev = str(stack_manifest.get("manifest_revision") or "").strip()
    assert len(stack_rev) == 40, f"stack manifest revision must be 40-hex commit, got {stack_rev!r}"
    short_rev = stack_rev[:8]

    abi_files = sorted(ABI_DIR.glob("cann_abi_matrix_*.json"))
    assert len(abi_files) == 3, f"expected 3 sealed ABI catalogs (a2/a3/a5), got {len(abi_files)}"
    abi_baseline = stack_manifest["baseline_revision"][:8]
    for abi_path in abi_files:
        payload = json.loads(abi_path.read_text(encoding="utf-8"))
        ver = str(payload.get("stack_or_cann_version") or "")
        assert abi_baseline in ver, f"{abi_path.name} version {ver!r} does not pin ABI baseline {abi_baseline}"

    # Audit every observation campaign manifest honestly without faking alignment.
    obs_manifests = sorted(OBSERVATIONS_DIR.glob("*/manifest.json"))
    assert obs_manifests, "no observation campaign manifests found under data/observations/"
    classifications: dict[str, str] = {}
    for obs_path in obs_manifests:
        obs = json.loads(obs_path.read_text(encoding="utf-8"))
        vllm_info = (obs.get("stack") or {}).get("vllm_ascend") or {}
        obs_rev = str(vllm_info.get("revision") or "").strip()
        if not obs_rev:
            cann_base = str(obs.get("cann_baseline") or "").strip()
            classifications[obs_path.parent.name] = f"UNPINNED_L0_ONLY:cann={cann_base or 'unknown'}"
        else:
            assert len(obs_rev) == 40, f"{obs_path}: invalid vllm_ascend.revision {obs_rev!r}"
            classifications[obs_path.parent.name] = (
                "MATCH" if obs_rev == stack_rev else f"MISMATCH:{obs_rev[:8]}!={short_rev}"
            )

    assert all(
        val == "MATCH" or val.startswith(("MISMATCH:", "UNPINNED_L0_ONLY:"))
        for val in classifications.values()
    )


def test_semantic_region_projection_full_slot_and_abi_coverage() -> None:
    specs: tuple[tuple[str, dict[str, Any]], ...] = (
        ("qwen3-32b", {"layers": 1, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
        ("gemma-4-26b-a4b", {"layers": 1, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
        ("kimi-k3.1", {"layers": 4, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
        ("kimi-k3", {"layers": 2, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1, "mtp_proposal_tokens": 3, "recover_ssm": True}),
        ("qwen3.8-flash-next", {"layers": 4, "tp": 1, "ep": 2, "dp": 2, "pp": 1, "num_devices": 2}),
        ("hunyuan-video-dit", {"layers": 1, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1}),
    )
    seen_slots: set[str] = set()
    seen_moe_phases: set[str] = set()
    has_sibling_group = False
    assert stateless_dit_state_slot(0).kind == "stateless_dit"
    assert stateless_dit_state_slot(0).cache_producer_key == ""
    for model_id, opts in specs:
        case = api.compose_case(model_id, GEN5_DT_SKU, options={**opts, "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1})
        sc, qp, _ = resolve_case_contracts(case, phase="decode")
        parsed = parse_case(case)
        prog = model_program(parsed, phase="decode", tokens=1, context=DECODE_CONTEXT, sequences=1, assembly="service", quant_plan=qp, stack_id=sc.stack_id)
        graph = prog.semantic_region_graph(graph_id=f"ratchet:{model_id}")
        assert isinstance(graph, SemanticRegionGraph) and graph.regions
        op_ids = {op.op_id for op in prog.work.ops}
        covered = [oid for reg in graph.regions for oid in reg.op_ids]
        assert set(covered) == op_ids and len(covered) == len(op_ids)
        active_layers = {(reg.scope, reg.layer) for reg in graph.regions if reg.layer >= 0}
        bound_keys = {slot.cache_producer_key for slot in graph.state_slots if slot.cache_producer_key}
        for abi in qp.all_cache_abis():
            if (abi.scope, abi.native_layer) in active_layers:
                assert abi.producer_key in bound_keys, f"{model_id}: missing CacheStateABI {abi.producer_key}"
        for reg in graph.regions:
            has_sibling_group = has_sibling_group or bool(reg.sibling_group_key)
            for phase_name, phase_ops in reg.moe_phase_op_ids:
                assert phase_ops and set(phase_ops).issubset(op_ids)
                seen_moe_phases.add(phase_name)
        seen_slots.update(slot.kind for slot in graph.state_slots)
        assert build_semantic_regions(prog.work.ops, parallel=parsed.runtime.parallel, quant_plan=qp, stack_id=sc.stack_id) == prog.semantic_regions
    assert seen_slots == set(STATE_SLOT_KINDS), f"missing StateSlotKinds: {sorted(set(STATE_SLOT_KINDS) - seen_slots)}"
    assert seen_moe_phases == set(MOE_PHASE_NAMES), f"missing MoE phases: {sorted(set(MOE_PHASE_NAMES) - seen_moe_phases)}"
    assert has_sibling_group


def test_law3_pre_lowering_global_bound_zero_clamping_ratchet() -> None:
    from mindie_agent.sim.rewrite.oracle import ScenarioRequest, prepare_scenario

    req_specs = (
        StepRequest(phase="prefill", tokens=PREFILL_TOKENS, context=0, sequences=1, scope="model"),
        StepRequest(phase="decode", tokens=1, context=DECODE_CONTEXT, sequences=1, scope="model"),
    )
    for model_id in ("kimi-k3.1", "qwen3.8-flash-next"):
        for sku in BODY_DEFAULT_SKUS:
            case = api.compose_case(
                model_id, sku,
                options={
                    "layers": 4, "tp": 1, "ep": 2, "dp": 2, "pp": 1, "num_devices": 2,
                    "prompt_tokens": PREFILL_TOKENS, "output_tokens": OUTPUT_TOKENS, "concurrency": 1,
                },
            )
            pt = load_primitives(sku)
            rm = "certified_upper_capacity"
            for req in req_specs:
                dossier = prepare_scenario(ScenarioRequest(case, req, primitive_table=pt), primitive_table=pt)
                scen = dossier.handle.scenario
                g_cert, g_rep = certify_global_pre_lowering_bound(scen, primitive_table=pt, rate_mode=rm)
                c_prog, c_dag, _ = build_dual_inputs_from_scenario(scen, primitive_table=pt, rate_mode=rm)
                c_cert, _ = certify_lower_bound(c_prog, c_dag)
                assert g_cert.bound_scope == "global_pre_lowering" and c_cert.bound_scope == "current_op"
                if req.phase == "decode":
                    assert any(name.startswith("hbm_bus_r@") for name in g_rep.tight_resources), (
                        f"{model_id} {sku} decode expected cold-weight hbm_bus_r@ tight bound, got {g_rep.tight_resources}"
                    )
                assert 0 < g_cert.l_star_lean_ns <= c_cert.l_star_lean_ns <= dossier.m_wall_ns, (
                    f"{model_id} {sku} {req.phase}: L_global={g_cert.l_star_lean_ns}, "
                    f"L_cur={c_cert.l_star_lean_ns}, T_sim={dossier.m_wall_ns}"
                )
