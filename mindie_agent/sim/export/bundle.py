# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scenario composition and read-only projection of evaluated Sim reporting rows."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.report import (
    DEFAULT_MIN_BATCHED_TOKENS,
    DEFAULT_MIN_MODEL_LEN,
    DEFAULT_MODEL_LEN_HEADROOM,
    DEFAULT_SCENARIO_OUTPUT_TOKENS,
    DEFAULT_SCENARIO_PROMPT_TOKENS,
    ExportBundle,
)
from mindie_agent.sim.schema.scenario import (
    ReadyStateAssumption,
    validate_deployment_mode,
)
from mindie_agent.sim.schema.stack import STACK_TRACKS, StackTrackSpec
from mindie_agent.sim.schema.step import StepRequest


class _BundleReceipt(Protocol):
    @property
    def bundle(self) -> ExportBundle: ...


def project_feature_track_report(
    report: Mapping[str, Any], track: StackTrackSpec,
) -> dict[str, Any]:
    """Preserve existing report evidence and fill gaps from active contract bindings."""
    active = {entry["id"]: dict(entry) for entry in report.get("active_mechanisms") or ()}
    for binding in track.active_bindings:
        if binding.mechanism_id not in active:
            active[binding.mechanism_id] = {
                **binding.to_dict(), "id": binding.mechanism_id,
            }
    return {**report, "active_mechanisms": list(active.values())}


def resolve_hardware_alias(
    hardware: str, topology_preset: str | None = None,
) -> tuple[str, str | None]:
    """Expand CLI hardware/pod aliases via single-source ``compose.inputs``."""
    from mindie_agent.sim.compose.inputs import (
        HARDWARE_ALIASES,
        HARDWARE_TOPOLOGY_ALIASES,
        _resolve_hardware,
    )

    raw = str(hardware or "").strip()
    key = raw.lower()
    if key in HARDWARE_TOPOLOGY_ALIASES:
        sku, preset = HARDWARE_TOPOLOGY_ALIASES[key]
        return sku, (topology_preset if topology_preset is not None else preset)
    if key in HARDWARE_ALIASES:
        return HARDWARE_ALIASES[key], topology_preset
    sku, _backend, alias_preset = _resolve_hardware(raw)
    return sku, (topology_preset if topology_preset is not None else (alias_preset or None))


_VALID_EXPORT_PHASES = frozenset({"decode", "prefill"})


def _resolve_export_phase(
    phase: str | None, mode: str | None, *,
    ttft_slo_ms: float | None, tpot_slo_ms: float | None,
) -> str:
    requested = str(phase or "").strip().lower()
    if requested and requested not in _VALID_EXPORT_PHASES:
        raise ModelingError(f"invalid_export_phase:{phase!r}")
    if mode == "pd_decode":
        if ttft_slo_ms is not None:
            raise ModelingError("pd_decode_forbids_ttft_slo_ms")
        if requested == "prefill":
            raise ModelingError("pd_decode_forbids_prefill_phase")
        return "decode"
    if mode == "pd_prefill":
        if tpot_slo_ms is not None:
            raise ModelingError("pd_prefill_forbids_tpot_slo_ms")
        if requested == "decode":
            raise ModelingError("pd_prefill_forbids_decode_phase")
        return "prefill"
    return requested or "decode"


def compose_export_case(
    model: str,
    hardware: str,
    *,
    topology_preset: str | None = None,
    dp: int = 1,
    tp: int = 1,
    dcp: int = 1,
    ep: int = 1,
    pp: int = 1,
    pcp: int = 1,
    prompt_tokens: int = DEFAULT_SCENARIO_PROMPT_TOKENS,
    output_tokens: int = DEFAULT_SCENARIO_OUTPUT_TOKENS,
    concurrency: int = 1,
    tpot_slo_ms: float | None = None,
    ttft_slo_ms: float | None = None,
    mtp_proposal_tokens: int = 0,
    mtp_acceptance_length: float = 1.0,
    feature_track: str = "shipping",
    quant: str | None = None,
    kv_cache_dtype: str | None = None,
    indexer_kv_dtype: str | None = None,
    engram_cpu_offload: bool | None = None,
    deployment_mode: str | None = None,
    runtime_stack: str | Path | Mapping[str, Any] | None = None,
    phase: str | None = None,
    ready_state_source: str = "pre_populated_hbm",
    exclude_optimizations: Sequence[str] = (),
    role: str | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    enable_chunked_prefill: bool | None = None,
    max_model_len: int | None = None,
    prefix_tokens: int | None = None,
    local_tp_axes: Mapping[str, int] | None = None,
) -> tuple[dict[str, Any], StepRequest]:
    """Compose a 4-mode validated scenario returning ``(case_dict, StepRequest)``."""
    from mindie_agent.sim.compose import compose_case
    from mindie_agent.sim.compose.runtime import resolve_step_contracts

    canonical_track = str(feature_track or "").strip().lower()
    if canonical_track not in STACK_TRACKS:
        raise ModelingError(
            f"invalid_stack_track:{feature_track!r}:expected one of {sorted(STACK_TRACKS)}"
        )

    validated_mode = None if deployment_mode is None else validate_deployment_mode(deployment_mode)
    eff_phase = _resolve_export_phase(
        phase, validated_mode, ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
    )

    sku, resolved_preset = resolve_hardware_alias(hardware, topology_preset)
    spec_toks = max(0, int(mtp_proposal_tokens))
    conc = max(1, int(concurrency))
    p_tok = max(1, int(prompt_tokens))
    o_tok = max(1, int(output_tokens))
    min_batched = max(
        p_tok * conc if eff_phase == "prefill" else conc * (1 + spec_toks),
        DEFAULT_MIN_BATCHED_TOKENS,
    )
    model_len = max(p_tok + o_tok + DEFAULT_MODEL_LEN_HEADROOM, DEFAULT_MIN_MODEL_LEN)
    compose_kw: dict[str, Any] = {
        "tp": max(1, int(tp)),
        "dp": max(1, int(dp)),
        "ep": max(1, int(ep)),
        "pp": max(1, int(pp)),
        "dcp": max(1, int(dcp)),
        "pcp": max(1, int(pcp)),
        "prompt_tokens": p_tok,
        "output_tokens": o_tok,
        "concurrency": conc,
        "max_num_seqs": max(1, int(max_num_seqs)) if max_num_seqs is not None else max(conc, 1),
        "max_num_batched_tokens": (
            max(1, int(max_num_batched_tokens)) if max_num_batched_tokens is not None else min_batched
        ),
        "max_model_len": max(1, int(max_model_len)) if max_model_len is not None else model_len,
        "mtp_proposal_tokens": spec_toks,
        "mtp_acceptance_length": float(mtp_acceptance_length),
        "_stack_phase": eff_phase,
        "feature_track": canonical_track,
    }
    if enable_chunked_prefill is not None:
        compose_kw["enable_chunked_prefill"] = bool(enable_chunked_prefill)
    if prefix_tokens is not None and int(prefix_tokens) > 0:
        compose_kw["prefix_tokens"] = int(prefix_tokens)
    if role is not None:
        compose_kw["role"] = str(role)
    if local_tp_axes:
        for axis, width in local_tp_axes.items():
            if int(width) > 1:
                compose_kw[str(axis)] = int(width)
    if tpot_slo_ms is not None:
        compose_kw["tpot_slo_ms"] = float(tpot_slo_ms)
    if ttft_slo_ms is not None:
        compose_kw["ttft_slo_ms"] = float(ttft_slo_ms)
    if resolved_preset:
        compose_kw["topology_preset"] = resolved_preset
    if runtime_stack is not None:
        compose_kw["runtime_stack"] = runtime_stack
    if quant is not None:
        compose_kw["quant"] = quant
    if kv_cache_dtype is not None:
        compose_kw["kv_cache_dtype"] = kv_cache_dtype
    if indexer_kv_dtype is not None:
        compose_kw["indexer_kv_dtype"] = indexer_kv_dtype
    if engram_cpu_offload is not None:
        compose_kw["engram_cpu_offload"] = bool(engram_cpu_offload)
    if validated_mode is not None:
        compose_kw["deployment_mode"] = validated_mode
    compose_kw["exclude_optimizations"] = tuple(exclude_optimizations)

    case_dict = compose_case(model=model, hardware=sku, **compose_kw)
    rt_meta = case_dict.setdefault("runtime", {}).setdefault("metadata", {})
    rt_meta["feature_track"] = canonical_track
    if validated_mode is not None:
        rt_meta["deployment_mode"] = validated_mode
    if validated_mode == "pd_decode":
        ready = ReadyStateAssumption(
            source=ready_state_source,  # type: ignore[arg-type]
            context_tokens=p_tok,
            layout="paged_kv",
        )
        rt_meta["ready_state_assumption"] = {
            "source": ready.source,
            "context_tokens": ready.context_tokens,
            "layout": ready.layout,
        }

    if eff_phase == "prefill":
        step_req = StepRequest(phase="prefill", tokens=p_tok, context=0, sequences=conc, scope="model")
    else:
        step_req = StepRequest(
            phase="decode", tokens=1 + spec_toks, context=p_tok, sequences=conc, scope="model",
        )
    _, _, lowering = resolve_step_contracts(case_dict, step_req)
    feature_report = rt_meta.get("feature_track_report")
    if lowering.track_spec is not None:
        feature_report = project_feature_track_report(feature_report or {}, lowering.track_spec)
    if feature_report is not None:
        rt_meta["feature_track_report"] = {**feature_report, "feature_track": canonical_track}
    return case_dict, step_req


def project_bundle(receipt: _BundleReceipt) -> ExportBundle:
    """Return the reporting rows already materialized by the evaluation origin."""
    return receipt.bundle
