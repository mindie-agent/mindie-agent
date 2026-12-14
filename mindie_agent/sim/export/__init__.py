# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Human-native productization exporters for ``mindie_sim`` (``msprof`` Trace & OOXML XLSX).

[Role] Expose the cohesive export domain package organized into focused modules:
  - ``models``: immutable data records, backend/readiness/submodule/L1-L2
    macro-module taxonomies, and hardware/quant storage constants;
  - ``kernel_catalog``: domain-standard Ascend submodule, macro-module, and
    multi-ecosystem kernel/readiness/tensor-contract classification (A5 MXFP &
    A2/A3 INT8/INT4 parity);
  - ``xlsx_memory``: worksheet projection of the origin memory ledger;
  - ``public_view``: strict allowlist-only public scenario/config, track label,
    brief, co-design opportunity, and artifact projectors;
  - ``comparison``: two-level semantic-atom alignment, L1/L2 aggregation,
    100%-conserved Sheet 4 cards, 3-track roadmap, parallelism co-design notes,
    and turnkey ``< 8 KB`` ``agent_brief.json`` + Markdown digest;
  - ``reconciliation``: canonical profiler ingest and four-layer comparison;
  - ``bundle``: scenario composition and projection of finalized report rows;
  - ``ooxml`` & ``xlsx_exporter``: zero-dependency OOXML ``.xlsx`` workbook;
  - ``trace_exporter``: streaming 1:1 full-model ``msprof`` ``trace_view.json``.
[Invariants] Strictly a top-layer consumer in the unidirectional import DAG;
  lower layers never import ``mindie_sim.export``. Zero heuristic fudge factors,
  zero banned Python recipe class names, and zero third-party OOXML deps.
[Timeouts & Locks] Delegates bounded execution and streaming writes to submodules;
  no locks or device contexts.
[Side-Effect Policy] Package import has zero filesystem or runtime side effects.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Literal
from uuid import uuid4
from zipfile import ZipFile

from mindie_agent.contracts.digest import canonical_bytes
from mindie_agent.core.io import atomic_write_bytes, sha256_file_with_size, staged_atomic_publish
from mindie_agent.core.locks import FileLock
from mindie_agent.sim.reconciliation import diff_campaigns, reconcile_four_layer
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import (
    ArtifactDescriptor,
    ArtifactRole,
    ArtifactSetReceipt,
    plan_artifact_set,
    resolve_dual_output_paths,
)
from mindie_agent.sim.schema.json_wire import PlainJsonValue, plain_json_value, project_json
from mindie_agent.sim.schema.memory import (
    CacheLedgerRow,
    MemoryCalculatorLedger,
    StageBudgetRow,
    WeightLedgerRow,
)
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.report import (
    AGENT_BRIEF_SCHEMA,
    BACKEND_ASCENDC,
    BACKEND_CANN,
    BACKEND_CATLASS,
    BACKEND_HCCL_MC2,
    BACKEND_TILELANG,
    BACKEND_TORCH_NPU,
    BACKEND_TRITON,
    BANNED_IMPLEMENTATION_NAMES,
    BINDING_BADGE_BOUND,
    BINDING_BADGE_UNBOUND,
    BINDING_STATE_BOUND,
    BINDING_STATE_MEASURED,
    BINDING_STATE_UNBOUND_FORMULA,
    DEFAULT_GAP_RADAR_TOP_K,
    DEFAULT_SCENARIO_OUTPUT_TOKENS,
    DEFAULT_SCENARIO_PROMPT_TOKENS,
    DEFAULT_TOP_OPTIMIZE_KERNELS,
    DEPLOYMENT_MODE_LABELS,
    EXPORT_BUNDLE_SCHEMA,
    GIB_BYTES,
    KERNEL_STATUS_EXISTING,
    KERNEL_STATUS_EXTEND_TILING,
    KERNEL_STATUS_FRAMEWORK,
    KERNEL_STATUS_NEW_OP,
    KERNEL_STATUS_NEW_OR_EXTEND,
    L1_MOD_ATTENTION,
    L1_MOD_COLLECTIVES,
    L1_MOD_MOE_FFN,
    L1_MOD_RESIDUAL_MEM,
    L1_MOD_SPEC_HEAD,
    MACRO_L1_HIERARCHY,
    MACRO_MOD_COLLECTIVES,
    MACRO_MOD_DENSE_FFN,
    MACRO_MOD_DRAFT_LAYERS,
    MACRO_MOD_DSA_LI,
    MACRO_MOD_ENGRAM,
    MACRO_MOD_GATED_O_PROJ,
    MACRO_MOD_KDA_GDN,
    MACRO_MOD_LATENT_ATTN,
    MACRO_MOD_MLA_PROLOG,
    MACRO_MOD_MOE_ROUTED,
    MACRO_MOD_MOE_ROUTER,
    MACRO_MOD_MOE_SHARED,
    MACRO_MOD_RESIDUAL_NORM,
    MACRO_MOD_VERIFY_HEAD,
    MACRO_MOD_VISION,
    MIB_BYTES,
    MODE_MODELING,
    MODE_SIMULATION,
    MXFP_GROUP_SIZE,
    PENDING_KIND_TO_OPTIMIZE,
    QUANT_RULE_CHECKPOINT_IGNORE,
    QUANT_RULE_FIXED_BF16,
    QUANT_RULE_FIXED_FP32,
    QUANT_RULE_FOLLOW_PRESET,
    QUANT_RULE_PRESET_LINEAR_FP8,
    RECONCILE_ABS_FLOOR_US,
    RECONCILE_APE_THRESHOLD_PCT,
    SUPPORTED_CACHE_DTYPES,
    SUPPORTED_WEIGHT_QUANTS,
    TRACK_CONFIG_ENV,
    TRACK_FRAMEWORK,
    TRACK_KERNEL,
    US_PER_MS,
    ActionRoadmapRow,
    AlignedComparisonRow,
    AscendKernelDescriptor,
    ComparisonRequest,
    ExportBundle,
    GapRadarRow,
    KernelObservationRow,
    LayerArchetypeSpec,
    MacroModuleRow,
    NewKernelBacklogItem,
    OperatorExportRow,
    PendingKernelItem,
    ReconciledKernelGroup,
    ReconciliationSummary,
    TraceExportSummary,
    TraceProjection,
    TraceScheduleEntry,
    XlsxProjection,
    format_binding_badge,
)

from .action_plan import (
    build_actionable_roadmap,
    build_new_kernel_backlog,
    build_parallelism_codesign_note,
    build_pending_kernel_details,
)
from .agent_brief import (
    build_agent_brief,
    build_modeling_agent_brief,
    encode_agent_brief,
    export_agent_brief,
    format_executive_digest_markdown,
)
from .bundle import (
    compose_export_case,
    project_bundle,
    resolve_hardware_alias,
)
from .comparison import (
    align_before_after_operators,
    assert_comparison_polarity,
    build_default_comparison_request,
    build_macro_module_breakdown,
    format_parallelism_codomain_summary,
)
from .kernel_catalog import (
    classify_macro_module,
    classify_submodule,
    extract_layer_index,
    resolve_operator_display_dtype,
)
from .matrix_projection import (
    build_bench_plan,
    build_bench_plans_by_sku,
    derive_physical_seq_cliffs,
    enumerate_parallel_arms,
    render_subgraph_plan_v1_compat,
)
from .matrix_writer import (
    MatrixExportReceipt,
    assert_zero_internal_jargon,
    export_operator_matrix,
    render_modeling_html,
)
from .modeling import modeling_payload
from .ooxml import ChartSeries, LineChartSpec, Workbook, Worksheet, cell_ref, column_letter
from .public_view import (
    PUBLIC_ARTIFACT_KEYS,
    PUBLIC_CONFIG_FIELD_ORDER,
    THREE_TRACK_LABELS,
    TRACK_DISPLAY_LABELS_EN,
    TRACK_DISPLAY_LABELS_ZH,
    diff_public_scenario_configs,
    format_track_label,
    is_same_public_config,
    project_agent_brief_mapping,
    project_artifacts,
    project_codesign_opportunities,
    project_pd_pool,
    project_public_effective_config,
    project_public_scenario_config,
    project_recommended_checkpoint,
    project_script_audit,
    project_serving_rules,
    project_two_step_gain,
    sanitize_public_text,
    sanitize_source_ref,
)
from .trace_exporter import export_msprof_trace as _write_trace
from .trace_projection import (
    MSPROF_PROCESS_SPEC,
    PID_FRAMEWORK,
    TID_FW_ENGINE,
    TID_FW_HOST_LAUNCH,
    TID_FW_LAYER_MSTX,
    TID_FW_SUBMODULE_MSTX,
    TRACE_EXPORT_RECEIPT_SCHEMA,
    iter_msprof_trace_events,
)
from .xlsx_exporter import (
    SHEET_BREAKDOWN,
    SHEET_MEASURED,
    SHEET_MEMORY,
    SHEET_PENDING_KERNELS,
    SHEET_SUMMARY,
    XLSX_EXPORT_RECEIPT_SCHEMA,
    WorkbookLanguage,
    XlsxExportSummary,
)
from .xlsx_exporter import (
    export_comparison_xlsx as _write_workbook,
)
from .xlsx_summary import render_modeling_workbook

_ARTIFACT_MANIFEST = "artifact_manifest.json"
_RUNS_DIRECTORY = ".runs"
_PUBLISH_LOCK = ".publish.lock"


def _fsync_directory(directory: Path) -> None:
    if os.name != "nt":
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _validate_artifact(path: Path) -> str:
    if path.suffix == ".xlsx":
        with ZipFile(path) as workbook:
            if "xl/workbook.xml" not in workbook.namelist() or workbook.testzip() is not None:
                raise ValueError(f"ARTIFACT_INVALID_WORKBOOK:{path.name}")
    if path.suffix == ".json":
        with path.open(encoding="utf-8") as stream:
            value: PlainJsonValue = json.load(stream)
        # The canonical encoder rejects non-finite numbers at any depth.
        canonical_bytes(value)
        if isinstance(value, dict):
            return str(value.get("schema", value.get("schema_version", "")))
    return ""


def _describe_artifact(
    role: ArtifactRole, path: Path, generation: Path, lang: Literal["en", "zh"],
) -> ArtifactDescriptor:
    schema = _validate_artifact(path)
    with path.open("rb+") as stream:
        os.fsync(stream.fileno())
    digest, size = sha256_file_with_size(path)
    locale = (
        "zh" if role == "xlsx_zh" else "en" if role.startswith("xlsx_") else
        lang if role in {"html_workbench", "agent_brief"} else "neutral"
    )
    return ArtifactDescriptor(
        role, locale, str(generation / path.name), path.name, f"sha256:{digest}", schema, size, digest,
        alias_of="xlsx_en" if role == "xlsx_compat" else "",
    )


def _guard_artifact_plan(plan: ArtifactSetReceipt) -> ArtifactSetReceipt:
    directory = plan.out_dir.value
    runs = (directory / _RUNS_DIRECTORY).resolve()
    destinations = dict(plan.destinations)
    if "artifact_manifest" in destinations:
        raise ValueError("ARTIFACT_MANIFEST_ROLE_RESERVED")
    for path in destinations.values():
        if path.resolve().is_relative_to(runs) or path.name == _ARTIFACT_MANIFEST:
            raise ValueError(f"ARTIFACT_PATH_COLLISION:{path.name}")
    # Include the publisher's lock inode in collision detection before opening it.
    plan_artifact_set({**destinations, "artifact_manifest": runs / _PUBLISH_LOCK}, out_dir=Override.of(directory))
    return plan_artifact_set(destinations, out_dir=Override.of(directory))


def _publish_trace_last(destination: tuple[ArtifactRole, Path]) -> bool:
    return destination[0] == "trace_view"


def publish_artifact_set(
    plan: ArtifactSetReceipt, render: Callable[[Path], Mapping[ArtifactRole, Path]], *, lang: Literal["en", "zh"] = "en",
) -> ArtifactSetReceipt:
    """Publish validated files as an immutable generation and advance the pointer last."""
    if not plan.out_dir.present:
        raise ValueError("ARTIFACT_GENERATION_REQUIRES_OUT_DIR")
    plan = _guard_artifact_plan(plan)
    directory = plan.out_dir.value
    runs = directory / _RUNS_DIRECTORY
    if runs.is_symlink():
        raise ValueError("ARTIFACT_PATH_COLLISION:.runs")
    runs.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    generation = runs / run_id
    with tempfile.TemporaryDirectory(dir=runs, prefix=f".{run_id}.", suffix=".staging") as temporary:
        staging = Path(temporary)
        files = dict(render(staging))
        planned_roles = set(dict(plan.destinations))
        allowed_roles = planned_roles | ({"non_kernel_ledger_json"} if "trace_view" in planned_roles else set())
        if planned_roles - files.keys() or files.keys() - allowed_roles:
            raise ValueError("ARTIFACT_GENERATION_ROLE_MISMATCH")
        if (set(files.values()) != set(staging.iterdir()) or len(set(files.values())) != len(files)
                or any(path.parent != staging or path.is_symlink() or not path.is_file()
                       or path.name == _ARTIFACT_MANIFEST or path.stat().st_nlink != 1 for path in files.values())):
            raise ValueError("ARTIFACT_INVALID_STAGED_FILE")
        brief = files.pop("agent_brief", None)
        artifacts = tuple(_describe_artifact(role, path, generation, lang) for role, path in sorted(files.items()))
        data_digest = sha256(canonical_bytes([plain_json_value(project_json(item)) for item in artifacts])).hexdigest()
        if brief is not None:
            data: PlainJsonValue = json.loads(brief.read_bytes())
            if not isinstance(data, dict):
                raise ValueError("ARTIFACT_INVALID_AGENT_BRIEF")
            data.update(run_id=run_id, data_manifest_sha256=data_digest)
            atomic_write_bytes(brief, encode_agent_brief(data))
            artifacts += (_describe_artifact("agent_brief", brief, generation, lang),)
        receipt = ArtifactSetReceipt(
            run_id=run_id, generation_dir=str(generation), manifest_pointer_path=str(plan.manifest_pointer_path),
            data_manifest_sha256=data_digest, artifacts=artifacts,
        )
        atomic_write_bytes(staging / _ARTIFACT_MANIFEST, canonical_bytes(plain_json_value(project_json(receipt))))
        _fsync_directory(staging)
        lock = runs / _PUBLISH_LOCK
        if lock.is_symlink() or (lock.exists() and lock.stat().st_nlink != 1):
            raise ValueError(f"ARTIFACT_PATH_COLLISION:{lock.name}")
        with FileLock(lock):
            plan = _guard_artifact_plan(plan)
            destinations = dict(plan.destinations)
            if "trace_view" in destinations and "non_kernel_ledger_json" in files:
                destinations.setdefault("non_kernel_ledger_json", destinations["trace_view"].with_name(
                    files["non_kernel_ledger_json"].name,
                ))
                plan = _guard_artifact_plan(plan_artifact_set(destinations, out_dir=Override.of(directory)))
            if generation.exists():
                raise FileExistsError(generation)
            staging.rename(generation)
            _fsync_directory(runs)
            aliases = []
            by_role = {item.role: item for item in artifacts}
            try:
                # The trace alias follows its referenced ledger, when present.
                for role, target in sorted(plan.destinations, key=_publish_trace_last):
                    item = by_role[role]
                    with Path(item.path).open("rb") as source:
                        staged_atomic_publish(target, source, expected_sha256=item.sha256, expected_size=item.bytes_written)
                    aliases.append(replace(item, path=str(target), rel_path=target.name, alias_of=item.alias_of or role))
                atomic_write_bytes(plan.manifest_pointer_path, canonical_bytes({
                    "run_id": run_id, "manifest": f"{_RUNS_DIRECTORY}/{run_id}/{_ARTIFACT_MANIFEST}",
                }))
            except TimeoutError:
                raise
            except OSError as error:
                complete = {item.path for item in aliases}
                failed = tuple(role for role, target in plan.destinations if str(target) not in complete)
                return replace(receipt, status="partial", artifacts=artifacts + tuple(aliases),
                               failed_roles=failed or ("artifact_manifest",), warnings=(str(error),))
        return replace(receipt, artifacts=artifacts + tuple(aliases))


def _published(receipt: ArtifactSetReceipt) -> None:
    if receipt.status != "published":
        raise ModelingError(f"artifact_publication_partial:{receipt.generation_dir}:{receipt.failed_roles}")


def export_msprof_trace(projection: TraceProjection, output_path: str | Path) -> TraceExportSummary:
    """Publish a sealed trace and its referenced ledger in one generation."""
    if not str(output_path):
        raise ValueError("export_msprof_trace_requires_output_path")
    output = Path(output_path)
    plan = plan_artifact_set({"trace_view": output}, out_dir=Override.of(output.parent))
    summary = projection.summary

    def render(staging: Path) -> dict[ArtifactRole, Path]:
        nonlocal summary
        target = staging / output.name
        summary = _write_trace(projection, target)
        files: dict[ArtifactRole, Path] = {"trace_view": target}
        for ledger in staging.glob("non_kernel_ledger.*.json"):
            if ledger != target:
                files["non_kernel_ledger_json"] = ledger
        return files

    _published(publish_artifact_set(plan, render))
    return replace(summary, output_path=str(output))


def export_comparison_xlsx(
    projection: XlsxProjection, output_path: str | Path, *,
    agent_brief_path: str | Path | None = None, lang: WorkbookLanguage = "both",
) -> XlsxExportSummary:
    """Publish the requested workbook languages and optional brief in one generation."""
    if not str(output_path):
        raise ValueError("export_comparison_xlsx_requires_output_path")
    output = Path(output_path)
    destinations = dict(resolve_dual_output_paths(output, lang))
    brief = Path(agent_brief_path) if agent_brief_path is not None else None
    if brief is not None:
        destinations["agent_brief"] = brief
    plan = plan_artifact_set(destinations, out_dir=Override.of(output.parent))
    summary = projection.summary

    def render(staging: Path) -> dict[ArtifactRole, Path]:
        nonlocal summary
        files = {role: staging / path.name for role, path in destinations.items()}
        summary = _write_workbook(projection, staging / output.name, agent_brief_path=files.get("agent_brief"), lang=lang)
        return files

    _published(publish_artifact_set(plan, render))
    return replace(summary, output_path=str(output), agent_brief_path=str(brief) if brief is not None else "")


__all__ = [
    "AGENT_BRIEF_SCHEMA",
    "ActionRoadmapRow",
    "AlignedComparisonRow",
    "AscendKernelDescriptor",
    "ChartSeries",
    "LineChartSpec",
    "MatrixExportReceipt",
    "assert_zero_internal_jargon",
    "build_bench_plan",
    "build_bench_plans_by_sku",
    "derive_physical_seq_cliffs",
    "enumerate_parallel_arms",
    "export_operator_matrix",
    "render_subgraph_plan_v1_compat",
    "BACKEND_ASCENDC",
    "BACKEND_CANN",
    "BACKEND_CATLASS",
    "BACKEND_HCCL_MC2",
    "BACKEND_TILELANG",
    "BACKEND_TORCH_NPU",
    "BACKEND_TRITON",
    "BANNED_IMPLEMENTATION_NAMES",
    "BINDING_BADGE_BOUND",
    "BINDING_BADGE_UNBOUND",
    "BINDING_STATE_BOUND",
    "BINDING_STATE_MEASURED",
    "BINDING_STATE_UNBOUND_FORMULA",
    "MODE_MODELING",
    "MODE_SIMULATION",
    "format_binding_badge",
    "format_parallelism_codomain_summary",
    "CacheLedgerRow",
    "ComparisonRequest",
    "DEFAULT_GAP_RADAR_TOP_K",
    "DEFAULT_SCENARIO_OUTPUT_TOKENS",
    "DEFAULT_SCENARIO_PROMPT_TOKENS",
    "DEFAULT_TOP_OPTIMIZE_KERNELS",
    "DEPLOYMENT_MODE_LABELS",
    "EXPORT_BUNDLE_SCHEMA",
    "ExportBundle",
    "GIB_BYTES",
    "GapRadarRow",
    "KERNEL_STATUS_EXISTING",
    "KERNEL_STATUS_EXTEND_TILING",
    "KERNEL_STATUS_FRAMEWORK",
    "KERNEL_STATUS_NEW_OP",
    "KERNEL_STATUS_NEW_OR_EXTEND",
    "KernelObservationRow",
    "L1_MOD_ATTENTION",
    "L1_MOD_COLLECTIVES",
    "L1_MOD_MOE_FFN",
    "L1_MOD_RESIDUAL_MEM",
    "L1_MOD_SPEC_HEAD",
    "LayerArchetypeSpec",
    "MACRO_L1_HIERARCHY",
    "MACRO_MOD_COLLECTIVES",
    "MACRO_MOD_DENSE_FFN",
    "MACRO_MOD_DRAFT_LAYERS",
    "MACRO_MOD_DSA_LI",
    "MACRO_MOD_ENGRAM",
    "MACRO_MOD_GATED_O_PROJ",
    "MACRO_MOD_KDA_GDN",
    "MACRO_MOD_LATENT_ATTN",
    "MACRO_MOD_MLA_PROLOG",
    "MACRO_MOD_MOE_ROUTED",
    "MACRO_MOD_MOE_ROUTER",
    "MACRO_MOD_MOE_SHARED",
    "MACRO_MOD_RESIDUAL_NORM",
    "MACRO_MOD_VERIFY_HEAD",
    "MACRO_MOD_VISION",
    "MIB_BYTES",
    "MSPROF_PROCESS_SPEC",
    "MXFP_GROUP_SIZE",
    "MacroModuleRow",
    "MemoryCalculatorLedger",
    "NewKernelBacklogItem",
    "OperatorExportRow",
    "PENDING_KIND_TO_OPTIMIZE",
    "PID_FRAMEWORK",
    "PUBLIC_ARTIFACT_KEYS",
    "PUBLIC_CONFIG_FIELD_ORDER",
    "PendingKernelItem",
    "QUANT_RULE_CHECKPOINT_IGNORE",
    "QUANT_RULE_FIXED_BF16",
    "QUANT_RULE_FIXED_FP32",
    "QUANT_RULE_FOLLOW_PRESET",
    "QUANT_RULE_PRESET_LINEAR_FP8",
    "RECONCILE_ABS_FLOOR_US",
    "RECONCILE_APE_THRESHOLD_PCT",
    "ReconciledKernelGroup",
    "ReconciliationSummary",
    "SHEET_BREAKDOWN",
    "SHEET_MEASURED",
    "SHEET_MEMORY",
    "SHEET_PENDING_KERNELS",
    "SHEET_SUMMARY",
    "SUPPORTED_CACHE_DTYPES",
    "SUPPORTED_WEIGHT_QUANTS",
    "StageBudgetRow",
    "THREE_TRACK_LABELS",
    "TID_FW_ENGINE",
    "TID_FW_HOST_LAUNCH",
    "TID_FW_LAYER_MSTX",
    "TID_FW_SUBMODULE_MSTX",
    "TRACE_EXPORT_RECEIPT_SCHEMA",
    "TRACK_CONFIG_ENV",
    "TRACK_DISPLAY_LABELS_EN",
    "TRACK_DISPLAY_LABELS_ZH",
    "TRACK_FRAMEWORK",
    "TRACK_KERNEL",
    "TraceExportSummary",
    "TraceScheduleEntry",
    "US_PER_MS",
    "WeightLedgerRow",
    "Workbook",
    "Worksheet",
    "XLSX_EXPORT_RECEIPT_SCHEMA",
    "XlsxExportSummary",
    "align_before_after_operators",
    "assert_comparison_polarity",
    "build_actionable_roadmap",
    "build_agent_brief",
    "build_modeling_agent_brief",
    "modeling_payload",
    "render_modeling_workbook",
    "render_modeling_html",
    "build_default_comparison_request",
    "project_bundle",
    "build_macro_module_breakdown",
    "build_new_kernel_backlog",
    "build_parallelism_codesign_note",
    "build_pending_kernel_details",
    "cell_ref",
    "classify_macro_module",
    "classify_submodule",
    "column_letter",
    "compose_export_case",
    "diff_public_scenario_configs",
    "export_agent_brief",
    "export_comparison_xlsx",
    "export_msprof_trace",
    "extract_layer_index",
    "format_executive_digest_markdown",
    "format_track_label",
    "is_same_public_config",
    "iter_msprof_trace_events",
    "project_agent_brief_mapping",
    "project_artifacts",
    "project_codesign_opportunities",
    "project_pd_pool",
    "project_public_effective_config",
    "project_public_scenario_config",
    "project_recommended_checkpoint",
    "project_script_audit",
    "project_serving_rules",
    "project_two_step_gain",
    "reconcile_four_layer",
    "diff_campaigns",
    "publish_artifact_set",
    "resolve_hardware_alias",
    "resolve_operator_display_dtype",
    "sanitize_public_text",
    "sanitize_source_ref",
]
