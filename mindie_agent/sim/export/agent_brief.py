# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded agent-brief/2 projection and executive digest."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Literal, TypeAlias

from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.sim.catalog.npu_checkpoints import normalize_hw_family, resolve_default_checkpoint
from mindie_agent.sim.ir.modeling_contracts import ModelingReport
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    Slot,
    metric_v1_value,
)
from mindie_agent.sim.schema.export_format import label, ns_to_ms_exact
from mindie_agent.sim.schema.json_wire import PlainJsonValue, plain_json_value, project_json
from mindie_agent.sim.schema.report import (
    AgentBriefReceipt,
    ComparisonRequest,
    ExportBundle,
)
from mindie_agent.sim.schema.report import (
    InfeasibleDiagnosticReceipt as InfeasibleDiagnosticReceipt,
)

from .action_plan import ComparisonPlan
from .modeling import MODEL_SCHEMA, modeling_payload
from .public_view import (
    AGENT_BRIEF_V2_SCHEMA,
    BRIEF_CI_LIMIT,
    BRIEF_REPRO_LIMIT,
    BRIEF_WIRE_LIMIT,
    ExportContractError,
    deployment_label,
    project_agent_brief_mapping,
    project_delivery,
    project_delivery_comparison,
    project_dual_track_bounds,
    project_export_surface,
    require_modeling_source,
    require_step_kpis,
)

AGENT_BRIEF_MAX_BYTES = BRIEF_WIRE_LIMIT + 1
AGENT_BRIEF_PRETTY_LIMIT_BYTES = BRIEF_CI_LIMIT
_REQUIRED_FIELDS_EXCEED_BUDGET = "AGENT_BRIEF_REQUIRED_FIELDS_EXCEED_BUDGET"
_BRIEF_SECTION_TIERS = {
    2: ("script_audit",),
    3: ("recommended_checkpoint", "generated_files"),
    4: ("dual_track_bounds", "comparison_decision", "observation"),
}


_BriefValue: TypeAlias = (
    None | JsonNull | bool | int | float | str | Sequence["_BriefValue"] | Mapping[str, "_BriefValue"]
)
_PlainBrief: TypeAlias = dict[str, PlainJsonValue]


def _wire_bytes(value: _BriefValue) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _brief_utf8_len(brief: Mapping[str, _BriefValue]) -> int:
    return len(_wire_bytes(brief))


def _compact_agent_brief_to_budget(brief: _PlainBrief) -> _PlainBrief:
    """Apply deterministic tiers to optional sections, leaving the core intact."""
    compact = dict(brief)
    previous = _brief_record(compact.pop("compaction_receipt", {}))
    omitted = _brief_record(previous.get("omitted_counts", {})).copy()
    tiers = ("T1", "T2", "T3", "T4", "T5")
    tier = previous.get("tier_applied", "T1")
    if not isinstance(tier, str):
        raise ExportContractError("AGENT_BRIEF_INVALID_COMPACTION_RECEIPT")
    start = tiers.index(tier)
    has_optional_evidence = bool(compact.get("kernel_actions") or compact.get("codesign_opportunities")) or any(
        key in compact for keys in _BRIEF_SECTION_TIERS.values() for key in keys
    )
    for index in range(start, len(tiers)):
        limit = BRIEF_CI_LIMIT if index == 0 else BRIEF_WIRE_LIMIT
        if index == 1 and isinstance(bounds_value := compact.get("dual_track_bounds"), dict):
            bounds = bounds_value.copy()
            attrs = _brief_array(bounds.get("attributions", []))
            if attrs:
                omitted["dual_track_attributions"] = len(attrs)
                bounds["attributions"] = []
                compact["dual_track_bounds"] = bounds
        for key in _BRIEF_SECTION_TIERS.get(index, ()):
            if key in compact:
                value = compact.pop(key)
                omitted[key] = len(value) if isinstance(value, list) or (key == "generated_files" and isinstance(value, dict)) else 1
        compact["compaction_receipt"] = {"tier_applied": tiers[index], "omitted_counts": omitted}
        # Minimal briefs retain the existing T5 wire-budget marker.
        if (index == 0 or has_optional_evidence or index == len(tiers) - 1) and _brief_utf8_len(compact) <= limit:
            return compact
    for key in ("codesign_opportunities", "kernel_actions"):
        items = _brief_array(compact.get(key, []))
        while len(items) > 1 and _brief_utf8_len(compact) > BRIEF_WIRE_LIMIT:
            items = items[:-1]
            compact[key] = items
            omitted[key] = _brief_int(omitted.get(key, 0)) + 1
    if _brief_utf8_len(compact) > BRIEF_WIRE_LIMIT:
        raise ExportContractError(_REQUIRED_FIELDS_EXCEED_BUDGET)
    return compact


def _bounded_repro(
    argv: Sequence[str], cmd: str, status: Literal["runnable", "template"],
) -> tuple[tuple[str, ...], str, Literal["runnable", "template"]]:
    if len(cmd.encode("utf-8")) > BRIEF_REPRO_LIMIT or len(_wire_bytes(argv)) > BRIEF_REPRO_LIMIT:
        return (), "", "template"
    return tuple(argv), cmd, status if cmd else "template"


def _checkpoint_for_sku(bundle: ExportBundle) -> Slot[Mapping[str, JsonValue]]:
    checkpoint = bundle.recommended_checkpoint
    if not checkpoint.present or not checkpoint.value:
        return EMPTY_SLOT
    family = normalize_hw_family(bundle.hardware_sku)
    if family not in {"a2", "a3", "a5"}:
        return EMPTY_SLOT
    expected = resolve_default_checkpoint(bundle.model_name, hw_family=family)
    if not expected.present or (checkpoint.value.get("repo_id"), checkpoint.value.get("quant_preset")) != (
        expected.value.repo_id, expected.value.quant_preset,
    ):
        return EMPTY_SLOT
    return checkpoint


def _brief_scenario(bundle: ExportBundle, lang: Literal["en", "zh"]) -> dict[str, str | int]:
    return {
        "model": bundle.model_name, "hardware_sku": bundle.hardware_sku, "phase": bundle.phase,
        "scope": bundle.scope, "deployment_mode": deployment_label(bundle.deployment_mode, lang),
        "topology_preset": bundle.topology_preset,
        "prompt_tokens": bundle.prompt_tokens, "output_tokens": bundle.output_tokens,
        "context_tokens": bundle.context_tokens, "concurrency_per_dp": bundle.sequences, "stack_label": bundle.stack_label,
    }


def _project_receipt(receipt: AgentBriefReceipt) -> _PlainBrief:
    raw = _brief_record(plain_json_value(project_json(receipt)))
    if receipt.domain_outcome == "infeasible":
        raw["status"] = "infeasible"
    return raw


def build_agent_brief_v2(
    bundle: ExportBundle,
    *,
    run_id: str = "",
    data_manifest_sha256: str = "",
    generated_files: Mapping[str, str] | None = None,
    script_audit: Mapping[str, _BriefValue] | None = None,
    comparison_plan: ComparisonPlan | None = None,
    lang: Literal["en", "zh"] = "en",
) -> _PlainBrief:
    """Build the v2 mandatory core from the finalized evaluation or diagnostic."""
    return _finish_brief(bundle, _build_raw_brief(
        bundle, run_id=run_id, data_manifest_sha256=data_manifest_sha256, generated_files=generated_files,
        script_audit=script_audit, comparison_plan=comparison_plan, lang=lang,
    ))


def _build_raw_brief(
    bundle: ExportBundle, *, run_id: str = "", data_manifest_sha256: str = "",
    generated_files: Mapping[str, str] | None, script_audit: Mapping[str, _BriefValue] | None,
    comparison_plan: ComparisonPlan | None, lang: Literal["en", "zh"],
) -> dict[str, _BriefValue]:
    surface = project_export_surface(bundle)
    diagnostic = surface.infeasible_receipt
    kpis = require_step_kpis(surface) if not diagnostic.present else None
    argv, cmd, repro_status = _bounded_repro(surface.repro_argv.value_or(()), surface.repro_cmd, surface.repro_status)
    workload = surface.workload_distribution
    gaps = surface.framework_capability_gaps
    if kpis is not None and not data_manifest_sha256:
        manifest = Path(__file__).resolve().parents[1] / "_data" / "primitives" / "manifest.json"
        try:
            data_manifest_sha256 = sha256(manifest.read_bytes()).hexdigest()
        except TimeoutError:
            raise
        except OSError as exc:
            raise ExportContractError("AGENT_BRIEF_DATA_MANIFEST_REQUIRED") from exc
    ranked: list[tuple[str, int]] = []
    walls: JsonObject = {}
    if kpis is not None:
        ranked = [
            ("cube", kpis.exposed_cube_ns), ("vector", kpis.exposed_vector_ns),
            ("hbm", kpis.exposed_hbm_ns), ("comm", kpis.exposed_comm_ns),
            ("aicpu", kpis.exposed_aicpu_ns), ("host_bubble", kpis.exposed_host_bubble_ns),
        ]
        ranked.sort(key=_bottleneck_rank)
        walls = {
            "b_active_per_dp": metric_v1_value(kpis.b_active_per_dp),
            "b_prefix_max": metric_v1_value(kpis.b_prefix_max),
            "b_sla_max": metric_v1_value(kpis.b_sla_max),
            "b_sla_certified_global": kpis.b_sla_certified_global,
            "b_vram_max": metric_v1_value(kpis.b_vram_max),
            "b_goodput_opt": metric_v1_value(kpis.b_goodput_opt),
            "unresolved_intervals": project_json(kpis.unresolved_intervals),
            "first_wall_hit": metric_v1_value(kpis.first_wall_hit),
            "second_wall_hit": metric_v1_value(kpis.second_wall_hit),
        }
    receipt = AgentBriefReceipt(
        domain_outcome="infeasible" if diagnostic.present else (
            "partial" if gaps or (kpis and kpis.sla_verdict == "UNRESOLVED") else "ok"
        ),
        scenario=_brief_scenario(surface, lang),
        repro_argv=argv, repro_cmd=cmd, repro_status=repro_status,
        repro_cmd_sha256=sha256((surface.repro_cmd or cmd).encode("utf-8")).hexdigest(),
        kpis=EMPTY_SLOT if kpis is None else Slot.of(kpis),
        origin_receipt_sha256=surface.origin_receipt_sha256,
        workload_fingerprint={
            "binding_sha256": surface.workload_binding_sha256,
            "dataset_fingerprint_sha256": workload.value.dataset_fingerprint_sha256 if workload.present else JsonNull.NULL,
            "profile_id": workload.value.profile_id if workload.present else JsonNull.NULL,
            "badge": workload.value.badge if workload.present else JsonNull.NULL,
            "workload_mode": workload.value.workload_mode if workload.present else JsonNull.NULL,
        },
        walls=walls,
        top_bottlenecks=tuple({"resource": name, "exposed_ns": ns} for name, ns in ranked[:3] if ns),
        framework_capability_gaps=gaps[:3], omitted_gap_count=max(0, len(gaps) - 3),
        run_id=run_id or surface.execution_key_sha256 or surface.graph_id,
        data_manifest_sha256=data_manifest_sha256,
        infeasible_receipt=diagnostic,
        unavailable_reason="pre_eval_infeasible" if diagnostic.present else "",
    )
    wire_receipt = _project_receipt(receipt)
    raw: dict[str, _BriefValue] = dict(wire_receipt)
    if lang == "zh":
        raw["lang"] = lang
    if surface.delivery is not None:
        delivery: _PlainBrief = project_delivery(surface)
        raw["delivery"] = delivery
        if not surface.delivery.hbm_feasible and kpis is not None:
            raw.update(domain_outcome="infeasible", status="infeasible")
            _brief_record(wire_receipt["kpis"])["sla_verdict"] = surface.delivery.sla_verdict
    if surface.calibration_basis.present:
        raw["observation"] = surface.calibration_basis.value
    if generated_files is not None:
        raw["generated_files"] = generated_files
    if kpis is not None:
        if surface.comparison_decision.present:
            raw["comparison_decision"] = plain_json_value(project_json(surface.comparison_decision.value))
        if (checkpoint := _checkpoint_for_sku(surface)).present:
            raw["recommended_checkpoint"] = checkpoint.value
        if surface.dual_track_bounds.present:
            bounds: _PlainBrief | None = project_dual_track_bounds(surface.dual_track_bounds.value)
            raw["dual_track_bounds"] = bounds
        if script_audit is not None:
            raw["script_audit"] = script_audit
        if comparison_plan is not None:
            raw["kernel_actions"] = [
                {**_brief_record(plain_json_value(project_json(item))), "kernel": item.target_kernel}
                for item in comparison_plan.pending_items[:5]
            ]
    return raw


def build_agent_brief(
    before_bundle: ExportBundle,
    after_bundle: ExportBundle | None = None,
    *,
    generated_files: Mapping[str, str] | None = None,
    script_audit: Mapping[str, _BriefValue] | None = None,
    comparison_plan: ComparisonPlan | None = None,
    comparison_request: ComparisonRequest | None = None,
    lang: Literal["en", "zh"] = "en",
) -> _PlainBrief:
    if after_bundle is not None:
        from .comparison import assert_comparison_polarity, build_default_comparison_request

        request = comparison_request or build_default_comparison_request(before_bundle, after_bundle)
        assert_comparison_polarity(before_bundle, after_bundle, request)
    brief = _build_raw_brief(
        after_bundle or before_bundle, generated_files=generated_files, script_audit=script_audit,
        comparison_plan=comparison_plan, lang=lang,
    )
    if after_bundle is not None:
        before, after = project_export_surface(before_bundle), project_export_surface(after_bundle)
        delivery_comparison: _PlainBrief = project_delivery_comparison(before, after)
        brief["delivery_comparison"] = {
            "before_origin_sha256": before.origin_receipt_sha256, "after_origin_sha256": after.origin_receipt_sha256,
            **delivery_comparison,
        }
    return _finish_brief(after_bundle or before_bundle, brief)


def _finish_brief(bundle: ExportBundle, brief: Mapping[str, _BriefValue]) -> _PlainBrief:
    projected = _project_public_brief(brief)
    if bundle.infeasible_receipt.present or not bundle.modeling_report.present:
        return _compact_agent_brief_to_budget(projected)
    report = bundle.modeling_report.value
    require_modeling_source(bundle)
    # The existing plugin consumes these three keys. Keep all estimates
    # tied to a ranked replay and trim only the opportunity prefix.
    for limit in range(3, -1, -1):
        wire = modeling_payload(report, opportunity_limit=limit)
        for key in ("tiered_optimization_ladder", "codesign_opportunities", "kernel_actions"):
            projected[key] = plain_json_value(wire[key])
        projected["modeling"] = {
            "t_sim_ns": report.t_sim_ns, "l_hw_global_ns": report.bounds.l_hw_global_ns,
            "physical_plan_sha256": report.physical_plan_sha256, "origin_receipt_sha256": report.origin_receipt_sha256,
            "primitive_table_sha256": report.primitive_table_sha256,
            "fusion_candidates": report.fusion_candidates, "optimization_candidates": report.optimization_candidates,
            "l_arch_practical_ns": report.bounds.l_arch_practical_ns,
            "fusion_evaluated": report.fusion_evaluated, "optimization_evaluated": report.optimization_evaluated,
            "opportunity_count": plain_json_value(wire["opportunity_count"]),
            "opportunities_truncated": plain_json_value(wire["opportunities_truncated"]),
        }
        if _brief_utf8_len(projected) <= BRIEF_WIRE_LIMIT:
            break
    return _compact_agent_brief_to_budget(projected)


def build_modeling_agent_brief(report: ModelingReport) -> JsonObject:
    """Keep conserved totals and counts even if a long kernel name exceeds the budget."""
    for limit in range(3, -1, -1):
        compact = modeling_payload(report, opportunity_limit=limit)
        if _brief_utf8_len(compact) <= BRIEF_WIRE_LIMIT:
            return compact
    raise ExportContractError(_REQUIRED_FIELDS_EXCEED_BUDGET)


def encode_agent_brief(brief: Mapping[str, _BriefValue]) -> bytes:
    if brief.get("schema") not in (AGENT_BRIEF_V2_SCHEMA, MODEL_SCHEMA):
        raise ExportContractError("AGENT_BRIEF_SCHEMA_REQUIRED:mindie-sim.agent-brief/2")
    payload = _wire_bytes(brief)
    if len(payload) > BRIEF_WIRE_LIMIT:
        raise ExportContractError(_REQUIRED_FIELDS_EXCEED_BUDGET)
    return payload


def _project_public_brief(raw: Mapping[str, _BriefValue]) -> _PlainBrief:
    projected: _PlainBrief = project_agent_brief_mapping(raw)
    return projected


def _brief_record(value: PlainJsonValue) -> _PlainBrief:
    if not isinstance(value, dict):
        raise ExportContractError("AGENT_BRIEF_RECORD_REQUIRED")
    return value


def _brief_array(value: PlainJsonValue) -> list[PlainJsonValue]:
    if not isinstance(value, list):
        raise ExportContractError("AGENT_BRIEF_RECORD_LIMIT")
    return value


def _brief_int(value: PlainJsonValue) -> int:
    if type(value) is not int:
        raise ExportContractError("AGENT_BRIEF_INVALID_VALUE")
    return value


def _bottleneck_rank(item: tuple[str, int]) -> tuple[int, str]:
    name, exposed_ns = item
    return -exposed_ns, name


def _legacy_infeasible_brief(raw: Mapping[str, _BriefValue]) -> Mapping[str, _BriefValue]:
    """Adapt the pinned CLI's pre-evaluation diagnostic to the v2 wrapper."""
    diagnostic = raw.get("infeasible_outcome")
    if raw.get("schema") != "mindie-sim.agent-brief/1" or not isinstance(diagnostic, Mapping):
        return raw
    return {
        "schema": AGENT_BRIEF_V2_SCHEMA, "status": "infeasible", "domain_outcome": "infeasible",
        "repro_cmd": "", "repro_status": "template", "kpis": None, "top_bottlenecks": [],
        "unavailable_reason": "pre_eval_infeasible", "scenario": raw.get("scenario_and_parallelism"),
        "infeasible_receipt": {
            "reason": diagnostic.get("limiting_constraint", "no_feasible_configuration"),
            "tried_dies": diagnostic.get("tried_dies", []),
            "required_hbm_gib": diagnostic.get("required_hbm_gib"), "usable_hbm_gib": diagnostic.get("usable_hbm_gib"),
            "min_feasible_dies": diagnostic.get("min_feasible_dies"), "suggested_cmd": diagnostic.get("suggested_cmd", ""),
        },
        "generated_files": raw.get("generated_files"),
    }


def export_agent_brief(
    first: Mapping[str, _BriefValue] | ExportBundle,
    second: str | Path | ExportBundle | None,
    third: str | Path | None = None,
    *,
    generated_files: Mapping[str, str] | None = None,
    script_audit: Mapping[str, _BriefValue] | None = None,
    comparison_plan: ComparisonPlan | None = None,
    comparison_request: ComparisonRequest | None = None,
    lang: Literal["en", "zh"] | None = None,
) -> Path | _PlainBrief:
    if isinstance(first, ExportBundle):
        if third is None:
            raise ValueError("export_agent_brief_requires_output_path")
        brief = build_agent_brief(
            first, second if isinstance(second, ExportBundle) else None, generated_files=generated_files,
            script_audit=script_audit, comparison_plan=comparison_plan, comparison_request=comparison_request,
            lang=lang or "en",
        )
        atomic_write_bytes(Path(third), encode_agent_brief(brief))
        return brief
    if second is None or isinstance(second, ExportBundle):
        raise ValueError("export_agent_brief_requires_output_path")
    raw = _legacy_infeasible_brief(first)
    if lang is not None:
        raw = {**raw, "lang": lang}
    brief = _compact_agent_brief_to_budget(_project_public_brief(raw))
    target = Path(second)
    atomic_write_bytes(target, encode_agent_brief(brief))
    return target


_DIGEST_ZH = {
    "Executive Digest": "执行摘要", "Infeasible": "配置不可行", "Minimum feasible dies": "最少所需芯片数",
    "Suggested command": "建议命令", "Step Latency": "单步延迟", "SLA": "SLA 判定",
    "Diagnostic step": "诊断单步", "Serving goodput per die": "单卡服务有效吞吐",
    "Dual-Track Bounds": "双路径性能界限", "Attribution": "归因", "Reproduce": "复现",
    "cube": "Cube 计算", "vector": "向量计算", "hbm": "HBM 访问", "comm": "通信",
    "aicpu": "AICPU 处理", "host_bubble": "主机调度空档",
    "tune": "调优", "framework_integration": "框架集成", "extend_abi": "ABI 扩展", "new_op": "新算子",
    "unresolved": "待确认", "PASS": "通过", "FAIL": "未通过", "UNCONSTRAINED": "无约束",
    "UNRESOLVED": "待确认", "INAPPLICABLE": "不适用", "runnable": "可执行", "template": "命令模板",
}


def format_executive_digest_markdown(brief: Mapping[str, _BriefValue], *, lang: Literal["en", "zh"] | None = None) -> str:
    clean = _project_public_brief(brief)
    scenario = _brief_record(clean["scenario"])
    lang = lang or ("zh" if clean.get("lang") == "zh" else "en")
    labels = _DIGEST_ZH if lang == "zh" else {}

    def tr(text: str) -> str:
        return labels.get(text, text)

    lines = [f"## MindIE-Sim {tr('Executive Digest')} · {scenario.get('model')} @ {scenario.get('hardware_sku')}", ""]
    if clean["domain_outcome"] == "infeasible" and clean["kpis"] is None:
        diagnostic = _brief_record(clean["infeasible_receipt"])
        lines.append(f"- {tr('Infeasible')} · `{diagnostic['reason']}`")
        if diagnostic["min_feasible_dies"] is not None:
            lines.append(f"- {tr('Minimum feasible dies')} · {diagnostic['min_feasible_dies']}")
        if diagnostic["suggested_cmd"]:
            lines.append(f"- {tr('Suggested command')} · `{diagnostic['suggested_cmd']}`")
    else:
        kpis = _brief_record(clean["kpis"])
        lines.extend((
            f"- {tr('Step Latency')} · {ns_to_ms_exact(_brief_int(kpis['step_span_ns'])):.6f} ms",
            f"- {tr('SLA')} · {tr(str(kpis['sla_verdict']))}",
        ))
        if delivery_value := clean.get("delivery"):
            delivery = _brief_record(delivery_value)
            if not delivery["hbm_feasible"]:
                verdict = "HBM 容量不足" if lang == "zh" else "Insufficient HBM capacity"
                lines.append(f"- {tr('Diagnostic step')} · {verdict}")
            if isinstance(goodput := delivery["serving_output_tps_per_die"], (int, float)):
                unit = "Token/秒" if lang == "zh" else "tokens/s"
                lines.append(f"- {tr('Serving goodput per die')} · {goodput:.3f} {unit}")
        for bottleneck in _brief_array(clean["top_bottlenecks"]):
            item = _brief_record(bottleneck)
            exposed = "暴露耗时 " if lang == "zh" else "Exposed "
            lines.append(f"- {tr(str(item['resource']))} · {exposed}{ns_to_ms_exact(_brief_int(item['exposed_ns'])):.6f} ms")
    if "dual_track_bounds" in clean:
        bounds = _brief_record(clean["dual_track_bounds"])
        totals = _brief_record(bounds.get("attribution_totals_ns", {}))
        lines.append(f"- {tr('Dual-Track Bounds')} (`{bounds['bound_scope']}`)")
        lines.append(f"- {tr('Attribution')} (`T_sim - U_fused`) · " + ", ".join(f"{tr(key)}={value} ns" for key, value in totals.items()))
    for action in _brief_array(clean.get("kernel_actions", [])):
        item = _brief_record(action)
        lines.append(f"- {label(str(item['category']), lang)} · {item['kernel']} (`{item['card_id']}`)")
    if clean["repro_cmd"]:
        lines.append(f"- {tr('Reproduce')} ({tr(str(clean['repro_status']))}) · `{clean['repro_cmd']}`")
    return "\n".join(lines) + "\n"


__all__ = [
    "AGENT_BRIEF_MAX_BYTES",
    "AGENT_BRIEF_PRETTY_LIMIT_BYTES",
    "build_agent_brief",
    "build_agent_brief_v2",
    "build_modeling_agent_brief",
    "encode_agent_brief",
    "export_agent_brief",
    "format_executive_digest_markdown",
]
