# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pair empirical observations with modeled baselines and summarize parity."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from mindie_agent.sim.primitives.loader import VerifiedCalibrationBundle
from mindie_agent.sim.reconciliation.ingest import (
    normalize_observation_row_us,
    observation_duration_us,
    observation_schema,
)
from mindie_agent.sim.schema.common import ModelingError

from .calibration_bundle import (
    MAX_BUNDLE_FILE_BYTES,
    STANDARD_CALIBRATION_FAMILIES,
    _verify_manifest,
    load_calibration_bundle,
)
from .values import _safe_float, _unwrap_model_input
from .workflow_catalog import normalize_hardware_probe

CALIBRATION_RECONCILE_SCHEMA = "mindie-sim.calibration-reconciliation/1"
MS_PER_SECOND = 1000.0
PERCENT_SCALE = 100.0
REGRESSION_MAPE_PCT_THRESHOLD = 10.0
REGRESSION_ABS_US_THRESHOLD = 2.0


def _opt_pos_int_field(mapping: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            ival = int(val)
            if ival > 0:
                return ival
    return None


def _extract_last_two_pos_ints(seq: Any) -> tuple[int, int] | None:
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)) or len(seq) < 2:
        return None
    d0 = _opt_pos_int_field({"v": seq[-2]}, "v")
    d1 = _opt_pos_int_field({"v": seq[-1]}, "v")
    if d0 is None or d1 is None:
        return None
    return d0, d1


def _extract_l0_shape_dims(
    row: Mapping[str, Any],
) -> tuple[int | None, int | None, int | None, int | None, str]:
    """Extract positive ``(m, n, k, groups, dtype)`` geometry from an L0 observation row."""
    dtype = str(row.get("dtype") or row.get("activation_dtype") or "bf16").strip().lower() or "bf16"
    sources: list[Mapping[str, Any]] = [row]
    for nested_key in ("shape", "shapes", "params", "canonical_shapes", "op_attrs"):
        nested = row.get(nested_key)
        if isinstance(nested, Mapping):
            sources.append(nested)

    m = n = k = groups = None
    for src in sources:
        m = m or _opt_pos_int_field(src, "m", "M", "tokens", "rows", "batch_tokens")
        n = n or _opt_pos_int_field(src, "n", "N", "out_features", "hidden_size", "cols")
        k = k or _opt_pos_int_field(src, "k", "K", "in_features")
        groups = groups or _opt_pos_int_field(src, "groups", "group_count", "num_experts", "experts", "E")

    if m is not None and n is not None and k is not None:
        return m, n, k, groups, dtype

    raw_shapes = row.get("canonical_shapes") or row.get("shapes") or row.get("shape")
    if isinstance(raw_shapes, Mapping):
        a_dims = _extract_last_two_pos_ints(
            raw_shapes.get("self") or raw_shapes.get("a") or raw_shapes.get("x") or raw_shapes.get("input")
        )
        b_dims = _extract_last_two_pos_ints(
            raw_shapes.get("mat2") or raw_shapes.get("b") or raw_shapes.get("weight") or raw_shapes.get("w")
        )
        if a_dims is not None:
            m = m or a_dims[0]
            if b_dims is not None:
                k = k or a_dims[1]
                n = n or (b_dims[1] if b_dims[0] == a_dims[1] else b_dims[0])
            else:
                n = n or a_dims[1]
        return m, n, k, groups, dtype

    if isinstance(raw_shapes, Sequence) and not isinstance(raw_shapes, (str, bytes)):
        if len(raw_shapes) >= 2:
            a_dims = _extract_last_two_pos_ints(raw_shapes[0])
            b_dims = _extract_last_two_pos_ints(raw_shapes[1])
            if a_dims is not None and b_dims is not None:
                m = m or a_dims[0]
                k = k or a_dims[1]
                n = n or (b_dims[1] if b_dims[0] == a_dims[1] else b_dims[0])
                return m, n, k, groups, dtype
        pair = _extract_last_two_pos_ints(raw_shapes)
        if pair is not None and len(raw_shapes) == 2:
            m = m or pair[0]
            n = n or pair[1]
    return m, n, k, groups, dtype


def _get_standalone_env(sku: str, env_cache: dict[str, Any]) -> Any:
    if sku in env_cache:
        return env_cache[sku]
    from mindie_agent.sim.backends.ascend import normalize_ascend_machine
    from mindie_agent.sim.public.environment import ExecutionEnvironment

    env = ExecutionEnvironment.from_hardware(normalize_ascend_machine({"sku": sku, "num_devices": 1}))
    env_cache[sku] = env
    return env


def _model_l0_baseline_us(
    family: str,
    row: Mapping[str, Any],
    *,
    sku: str,
    env_cache: dict[str, Any],
) -> float | None:
    """Compute a pure-CPU ``mindie_sim`` baseline timing (us) from L0 operator geometry when present."""
    fam = str(family or "").strip().lower()
    m, n, k, groups, dtype = _extract_l0_shape_dims(row)
    try:
        res = _simulate_l0(row, _get_standalone_env(sku, env_cache), fam, (m, n, k, groups, dtype))
    except ValueError:
        return None
    if not isinstance(res, Mapping):
        return None
    dur_ms = _safe_float(res.get("duration_ms"))
    return (dur_ms * MS_PER_SECOND) if (dur_ms is not None and dur_ms > 0.0) else None


def _simulate_l0(row, env, family, dims):
    from .api import simulate_aclnn_call

    m, n, k, groups, dtype = dims
    api = row.get("upstream_abi") or row.get("api")
    if api and row.get("tensors"):
        return simulate_aclnn_call(env, api=api, tensors=row["tensors"], attrs=row.get("attrs"))
    if m and n and k and family in {"matmul", "gemm"}:
        return simulate_aclnn_call(env, api="aclnnMatmul", m=m, n=n, k=k, dtype=dtype)
    if m and n and k and family in {"gmm", "moe", "grouped_gemm"}:
        return simulate_aclnn_call(
            env, api="aclnnGroupedMatmulV4", m=m, n=n, k=k, groups=groups or 1, dtype=dtype,
        )
    if m and n and family == "norm":
        tensors = {"x": {"shape": [m, n], "dtype": dtype}, "gamma": {"shape": [n], "dtype": dtype}}
        return simulate_aclnn_call(env, api="aclnnRmsNorm", tensors=tensors)
    return None


def _model_subgraph_baseline_ms(
    row: Mapping[str, Any],
    *,
    model_spec_or_id: Any,
    sku: str,
    topology_preset: str | None,
) -> float | None:
    """Compute a pure-CPU 1-layer subgraph baseline (ms) via ``compose_case`` + ``evaluate_step``."""
    model_ref = row.get("model") if row.get("model") is not None else model_spec_or_id
    if model_ref is None:
        return None
    raw_phase = str(row.get("phase") or "").strip().lower()
    case_id_low = str(row.get("case_id") or "").strip().lower()
    has_geom = any(
        row.get(key) is not None
        for key in ("phase", "tokens", "input_len", "prompt_tokens", "context", "batch_size", "sequences")
    )
    if not has_geom and "prefill" not in case_id_low and "decode" not in case_id_low:
        return None
    if raw_phase in {"prefill", "decode"}:
        phase = raw_phase
    elif "prefill" in case_id_low:
        phase = "prefill"
    else:
        phase = "decode"

    layers = _opt_pos_int_field(row, "layers") or 1
    batch = _opt_pos_int_field(row, "sequences", "batch_size") or 1
    input_len = _opt_pos_int_field(row, "input_len", "prompt_tokens", "tokens", "context") or 128
    output_len = _opt_pos_int_field(row, "output_len", "output_tokens") or 32
    tokens = _opt_pos_int_field(row, "tokens") or (input_len if phase == "prefill" else 1)
    raw_ctx = row.get("context")
    context = (
        int(raw_ctx)
        if isinstance(raw_ctx, (int, float)) and not isinstance(raw_ctx, bool) and int(raw_ctx) >= 0
        else (0 if phase == "prefill" else input_len)
    )

    from mindie_agent.sim.compose import compose_case
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.schema.step import StepRequest

    try:
        case_doc = compose_case(
            _unwrap_model_input(model_ref),
            sku,
            layers=layers,
            tp=_opt_pos_int_field(row, "tp") or 1,
            dp=_opt_pos_int_field(row, "dp") or 1,
            ep=_opt_pos_int_field(row, "ep") or 1,
            pp=_opt_pos_int_field(row, "pp") or 1,
            prompt_tokens=input_len,
            output_tokens=output_len,
            concurrency=batch,
            topology_preset=topology_preset,
            quant=row.get("quant", "bf16"),
        )
        scope = row.get("scope") or "model"
        request = StepRequest(phase=phase, tokens=tokens, context=context, sequences=batch, scope=scope)
        spine = CanonicalOriginSpine(case_doc)
        environment = spine.resolve_environment(request)
        graph = spine.build_logical_graph(request, environment)
        receipt = spine.evaluate(spine.compile_physical_plan(graph, environment.hardware), scope)
    except ModelingError:
        return None
    return receipt.summary.step_span_us / MS_PER_SECOND


def _read_jsonl_sample_pairs(
    shard_path: Path,
    warnings_out: list[str],
    *,
    family: str = "",
    sku: str | None = None,
    env_cache: dict[str, Any] | None = None,
    verified: VerifiedCalibrationBundle | None = None,
) -> list[tuple[float, float]]:
    if verified is not None:
        lines = verified.read_member(shard_path, "l0_observations").decode("utf-8").splitlines()
    else:
        lines = _read_empirical_shard(shard_path, warnings_out)
    pairs: list[tuple[float, float]] = []
    cache = env_cache if env_cache is not None else {}
    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            warnings_out.append(f"shard_invalid_json:{shard_path.name}:{line_no}:{exc.msg}")
            continue
        if not isinstance(row, Mapping):
            continue
        o_val = (
            normalize_observation_row_us(row, expected_boundary="device_kernel") if observation_schema(row) is not None else
            (observation_duration_us(row) or _safe_float(row.get("p50_us") or row.get("meas_p50_us") or row.get("observed_us")))
            if row.get("qualified", True) is True else None
        )
        b_val = _safe_float(row.get("baseline_us") or row.get("pred_us") or row.get("sim_us"))
        if o_val is not None and o_val > 0.0 and (b_val is None or b_val <= 0.0) and sku:
            fam_label = str(row.get("op_family") or family or "").strip()
            b_val = _model_l0_baseline_us(fam_label, row, sku=sku, env_cache=cache)
        if o_val is not None and o_val > 0 and b_val is not None and b_val > 0.0:
            pairs.append((o_val, b_val))
    return pairs


def _read_empirical_shard(path: Path, warnings: list[str]) -> list[str]:
    if not path.is_file():
        return []
    try:
        if path.stat().st_size > MAX_BUNDLE_FILE_BYTES:
            warnings.append(f"shard_exceeds_limit:{path.name}")
            return []
        return path.read_text(encoding="utf-8").splitlines()
    except TimeoutError:
        raise
    except OSError as exc:
        warnings.append(f"shard_read_failed:{path.name}:{type(exc).__name__}")
        return []


def _collect_family_samples(
    raw_bundle: Mapping[str, Any],
    bundle_dir: Path | None,
    warnings_out: list[str],
    *,
    sku: str | None = None,
    env_cache: dict[str, Any] | None = None,
    verified: VerifiedCalibrationBundle | None = None,
) -> dict[str, list[tuple[float, float]]]:
    """Extract ``(observed_us, baseline_us)`` pairs per operator family from bundle summary/shards."""
    samples: dict[str, list[tuple[float, float]]] = {}
    emp = raw_bundle.get("empirical_summary") if isinstance(raw_bundle.get("empirical_summary"), Mapping) else {}
    l0_fams = emp.get("l0_families") if isinstance(emp.get("l0_families"), Mapping) else {}
    cache = env_cache if env_cache is not None else {}

    for fam_name, meta in l0_fams.items():
        if not isinstance(meta, Mapping):
            continue
        fam_key = str(fam_name)
        fam_rows = samples.setdefault(fam_key, [])
        obs_us = (
            normalize_observation_row_us(meta, expected_boundary="device_kernel") if observation_schema(meta) is not None else
            observation_duration_us(meta) or _safe_float(meta.get("meas_p50_us") or meta.get("observed_us") or meta.get("p50_us"))
        )
        base_us = _safe_float(meta.get("baseline_us") or meta.get("pred_us") or meta.get("sim_us"))
        if obs_us is not None and obs_us > 0.0 and (base_us is None or base_us <= 0.0) and sku:
            base_us = _model_l0_baseline_us(fam_key, meta, sku=sku, env_cache=cache)
        if obs_us is not None and base_us is not None and base_us > 0.0:
            fam_rows.append((obs_us, base_us))
        if bundle_dir is not None and (artifact_rel := meta.get("artifact")):
            path = (bundle_dir / artifact_rel).resolve()
            if not path.is_relative_to(bundle_dir.resolve()):
                raise ModelingError(f"calibration_bundle_member_path_invalid:{artifact_rel}")
            fam_rows.extend(_read_jsonl_sample_pairs(
                path, warnings_out, family=fam_key, sku=sku, env_cache=cache, verified=verified,
            ))
    return samples


def _compute_parity_stats(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    if not pairs:
        return {
            "sample_count": 0,
            "mape_pct": None,
            "p90_ape_pct": None,
            "signed_bias_pct": None,
            "max_abs_diff_us": None,
            "regression_flag": False,
        }
    apes: list[float] = []
    signed: list[float] = []
    abs_diffs: list[float] = []
    for obs_us, base_us in pairs:
        denom = max(abs(base_us), 1e-9)
        rel_pct = ((obs_us - base_us) / denom) * PERCENT_SCALE
        signed.append(rel_pct)
        apes.append(abs(rel_pct))
        abs_diffs.append(abs(obs_us - base_us))
    apes_sorted = sorted(apes)
    p90_idx = min(len(apes_sorted) - 1, int(math.ceil(0.9 * len(apes_sorted))) - 1)
    mape = sum(apes) / len(apes)
    p90_ape = apes_sorted[max(0, p90_idx)]
    bias = sum(signed) / len(signed)
    max_abs = max(abs_diffs)
    is_reg = mape > REGRESSION_MAPE_PCT_THRESHOLD and max_abs > REGRESSION_ABS_US_THRESHOLD
    return {
        "sample_count": len(pairs),
        "mape_pct": round(mape, 4),
        "p90_ape_pct": round(p90_ape, 4),
        "signed_bias_pct": round(bias, 4),
        "max_abs_diff_us": round(max_abs, 4),
        "regression_flag": is_reg,
    }


def _subgraph_pairs(observed, model_spec_or_id, hardware):
    if observed is None:
        return []
    rows = [observed] if isinstance(observed, Mapping) else observed
    pairs = []
    for row in rows:
        obs_ms = _safe_float(row.get("observed_ms") or row.get("measured_ms") or row.get("busy_union_ms"))
        obs_us = observation_duration_us(row) or _safe_float(
            row.get("observed_us") or row.get("p50_us") or row.get("meas_p50_us")
        )
        if obs_ms is None and obs_us is not None:
            obs_ms = obs_us / MS_PER_SECOND
        pred_ms = _safe_float(row.get("predicted_ms") or row.get("sim_ms") or row.get("baseline_ms"))
        pred_us = _safe_float(row.get("baseline_us") or row.get("pred_us") or row.get("sim_us"))
        if pred_ms is None and pred_us is not None:
            pred_ms = pred_us / MS_PER_SECOND
        if obs_ms and obs_ms > 0 and (pred_ms is None or pred_ms <= 0) and hardware["supported"]:
            pred_ms = _model_subgraph_baseline_ms(
                row, model_spec_or_id=model_spec_or_id, sku=hardware["sku"],
                topology_preset=hardware["topology_preset"],
            )
        if obs_ms and obs_ms > 0 and pred_ms and pred_ms > 0:
            pairs.append((obs_ms * MS_PER_SECOND, pred_ms * MS_PER_SECOND))
    return pairs


def reconcile_calibration_bundle(
    bundle_path_or_dict: Path | str | Mapping[str, Any],
    *,
    model_spec_or_id: str | Path | Mapping[str, Any] | None = None,
    sku: str | None = None,
    observed_subgraphs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute pure-CPU per-op and overall parity vs ``sim`` baseline and emit ``sim_alignment``."""
    loaded = load_calibration_bundle(
        bundle_path_or_dict,
        target_sku=sku,
        allow_cross_sku_overlay=False,
    )
    bundle_path_str = loaded.get("bundle_path")
    bundle_file = Path(bundle_path_str) if bundle_path_str else None
    bundle_dir = bundle_file.parent if bundle_file is not None else None
    raw_bundle = loaded["raw_bundle"]
    verified = _verify_manifest(raw_bundle, bundle_file)
    if verified is not None and verified.manifest_sha256 != loaded["bundle_sha256"]:
        raise ModelingError("calibration_bundle_sha256_mismatch")
    resolved_sku = str(loaded.get("target_sku") or loaded.get("bundle_sku") or "Ascend910_9392")
    hw_info = normalize_hardware_probe(resolved_sku)

    parse_warnings: list[str] = []
    env_cache: dict[str, Any] = {}
    samples_by_family = _collect_family_samples(
        raw_bundle,
        bundle_dir,
        parse_warnings,
        sku=resolved_sku if hw_info.get("supported") else None,
        env_cache=env_cache, verified=verified,
    )
    family_parity: dict[str, dict[str, Any]] = {}
    all_pairs: list[tuple[float, float]] = []
    regression_flags: list[dict[str, Any]] = []

    for fam, pairs in sorted(samples_by_family.items()):
        stats = _compute_parity_stats(pairs)
        family_parity[fam] = stats
        all_pairs.extend(pairs)
        if stats["regression_flag"]:
            regression_flags.append({
                "family": fam,
                "mape_pct": stats["mape_pct"],
                "signed_bias_pct": stats["signed_bias_pct"],
                "max_abs_diff_us": stats["max_abs_diff_us"],
            })

    sub_pairs = _subgraph_pairs(observed_subgraphs, model_spec_or_id, hw_info)
    subgraph_parity = _compute_parity_stats(sub_pairs) if observed_subgraphs is not None else None
    all_pairs.extend(sub_pairs)

    overall_stats = _compute_parity_stats(all_pairs)
    covered = sorted(
        fam for fam, stats in family_parity.items() if int(stats.get("sample_count") or 0) > 0
    )
    if not covered and subgraph_parity is not None and int(subgraph_parity.get("sample_count") or 0) > 0:
        covered = ["one_layer_subgraph"]
    covered_set = set(covered)
    fallback_fams = [fam for fam in STANDARD_CALIBRATION_FAMILIES if fam not in covered_set]
    for fam in sorted(family_parity):
        if fam not in covered_set and fam not in fallback_fams:
            fallback_fams.append(fam)

    aligned = bool(overall_stats["sample_count"] > 0 and len(covered) > 0)
    resolved_phase = "phase_b_sim_aligned" if aligned else "phase_a_empirical"
    resolved_provenance = "user-calibrated-sim-aligned" if aligned else "user-calibrated-empirical"
    out_warnings = [*loaded["warnings"], *parse_warnings]
    if not aligned:
        out_warnings.append("sim_alignment_zero_matched_samples")

    raw_align = raw_bundle.get("sim_alignment") if isinstance(raw_bundle.get("sim_alignment"), Mapping) else {}
    overlay_refs = deepcopy(dict(raw_align.get("overlay_refs") or {}))
    model_id_label = (
        str(model_spec_or_id)
        if isinstance(model_spec_or_id, (str, Path))
        else (str(model_spec_or_id.get("model_id") or model_spec_or_id.get("model_type") or "inline")
              if isinstance(model_spec_or_id, Mapping) else None)
    )

    return {
        "schema": CALIBRATION_RECONCILE_SCHEMA,
        "phase": resolved_phase,
        "bundle_tier": resolved_phase,
        "provenance": resolved_provenance,
        "sku": resolved_sku,
        "model_id": model_id_label,
        "bundle_sha256": loaded["bundle_sha256"],
        "sim_alignment": {
            "present": aligned,
            "phase": resolved_phase,
            "baseline_id": f"sim-builtin:{resolved_sku}",
            "sample_count": overall_stats["sample_count"],
            "overall_mape_pct": overall_stats["mape_pct"],
            "overall_p90_ape_pct": overall_stats["p90_ape_pct"],
            "overall_bias_pct": overall_stats["signed_bias_pct"],
            "covered_families": covered,
            "baseline_fallback_families": fallback_fams,
            "family_parity": family_parity,
            "regression_flags": regression_flags,
            "subgraph_parity": subgraph_parity,
            "overlay_refs": overlay_refs,
        },
        "warnings": out_warnings,
    }
