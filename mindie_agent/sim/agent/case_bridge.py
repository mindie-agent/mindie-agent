# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sim Agent wire contracts and step binding.

[Role] Decode C7, capture, calibration and advisor inputs into immutable records
  before replay, projection or deployment planning.
[Invariants] Alias declarations agree in type and value. Only missing fields
  receive defaults. Observed timings stay outside executable declarations.
[Timeouts & Locks] Uses local model and hardware declarations without device access.
[Side-Effect Policy] Builds detached requests and reports without mutating inputs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, TypeVar, runtime_checkable

from mindie_agent.contracts.ir.spine import Phase as TextPhase
from mindie_agent.contracts.ir.types import CaptureMode
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.outcome import Deadline
from mindie_agent.sim.explain import (
    CausalExplainMap,
    CausalExplainMapBuilder,
    CausalStage,
)
from mindie_agent.sim.frontend import FrontendCompiledStep
from mindie_agent.sim.ir.bindings import OccurrenceKey
from mindie_agent.sim.ir.modeling_contracts import Bottleneck
from mindie_agent.sim.ir.op_domain_contracts import MatrixEpilogueContract
from mindie_agent.sim.ir.origin_receipt import BoundType, EvaluatedKernelReceipt
from mindie_agent.sim.ir.sla_ramp import SolveBudgetController
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.structure import (
    CASE_SECTIONS,
    decode_case_document,
    decode_model,
    decode_runtime_parallel,
    decode_software,
    wire_field_names,
)
from mindie_agent.sim.resolve import ResolvedStep, resolve_step
from mindie_agent.sim.resolve.case_input import case_request_to_resolved_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    PlainJsonValue,
    WireFields,
    encode_json,
    is_json_object,
    is_plain_object,
    is_wire_null,
    normalize_json_object,
    plain_json_object,
    wire_mapping,
)
from mindie_agent.sim.schema.model import ModelSpec, RequestSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case, reject_diagnostic_case
from mindie_agent.sim.schema.runtime_evidence import ProfileStepEntry
from mindie_agent.sim.schema.step import Phase, StepRequest, StructureRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import (
    DecodeRequest,
    DenoiseRequest,
    PrefillRequest,
    SimulationSpec,
    StepWorkloadRequest,
    VerifyRequest,
    WorkloadSpec,
)
from mindie_agent.sim.spec.overrides import UNSET, Maybe, is_set, resolve_or

from .compare import extract_bottlenecks_ns

if TYPE_CHECKING:
    from mindie_agent.sim import cohort_accuracy as accuracy
    from mindie_agent.sim.calibration.bundle import CalibrationBundleInfo
    from mindie_agent.sim.calibration.parity import ParityPair
    from mindie_agent.sim.ir import FirstTokenCommitBoundary, ResolvedHardwareEnv
    from mindie_agent.sim.primitives.schema import PrimitiveTable
    from mindie_agent.sim.spec import ExpertOverrides, OptimizationSpec
    from mindie_agent.sim.spec.types import InlineModelConfig


_NS_PER_US_INT: Final[int] = 1_000
_BOUND_TYPE_TO_BOTTLENECK: Final[MappingProxyType[BoundType, Bottleneck]] = MappingProxyType({
    "aic": Bottleneck.CUBE,
    "aiv": Bottleneck.VECTOR_ALU,
    "aicpu": Bottleneck.AICPU,
    "hbm": Bottleneck.HBM_SHARED,
    "l2": Bottleneck.L2,
    "link": Bottleneck.HCCL,
    "host_dma": Bottleneck.PCIE,
    "launch": Bottleneck.HOST_DISPATCH,
    "overlap_wait": Bottleneck.STREAM_WAIT_BUBBLE,
    "zero_work": Bottleneck.STREAM_WAIT_BUBBLE,
})


_WireInput = TypeVar("_WireInput")
CaseDocument: TypeAlias = Mapping[str, JsonTree]
CheckpointInput: TypeAlias = ModelSpec | str | Path | CaseDocument


@dataclass(frozen=True, slots=True)
class AdvisorCheckpointQuery:
    model: ModelSpec
    parallel: ParallelSpec

    def weight_bytes(self) -> tuple[int, int]:
        from mindie_agent.sim.catalog.weights import stage_weight_decomposition

        if self.parallel.pp != 1:
            raise ModelingError("advisor_checkpoint_requires_single_pipeline_stage")
        match stage_weight_decomposition(self.model, self.parallel):
            case [{"total_bytes": float() as total, "quant_metadata_bytes": float() as metadata}] if (
                total.is_integer() and metadata.is_integer() and 0 <= metadata <= total
            ):
                return int(total), int(metadata)
        raise ModelingError("invalid_advisor_stage_weight_bytes")


@dataclass(frozen=True, slots=True)
class BoundProfilerCaseIngress:
    case: Case
    request: StepRequest


@dataclass(frozen=True, slots=True)
class NativeOpMetadata:
    packed_weight_bytes: Slot[int]
    matrix_groups: Slot[int]
    matrix_epilogue: Slot[MatrixEpilogueContract]


def _matrix_epilogue(value: JsonValue, path: str) -> MatrixEpilogueContract:
    row = WireFields(wire_mapping(value, f"invalid_{path}"), path)
    row.only(wire_field_names(MatrixEpilogueContract) | {"kind"})
    row.choice("kind", ("row_column_scale",), "row_column_scale")
    epilogue = MatrixEpilogueContract(
        row_scale_bytes=row.number("row_scale_bytes"),
        column_scale_bytes=row.number("column_scale_bytes"),
        operations_per_output=row.number("operations_per_output"),
        row_scale_broadcast=row.flag("row_scale_broadcast"),
        column_scale_broadcast=row.flag("column_scale_broadcast"),
    )
    if min(epilogue.row_scale_bytes, epilogue.column_scale_bytes, epilogue.operations_per_output) < 0:
        raise ModelingError(f"negative_matrix_epilogue_work:{path}")
    return epilogue


def decode_native_metadata(entries: Sequence[tuple[str, JsonTree]]) -> NativeOpMetadata:
    raw: dict[str, JsonTree] = {}
    for key, value in entries:
        if key in raw:
            raise ModelingError(f"duplicate_native_metadata:{key}")
        raw[key] = value
    row = WireFields(normalize_json_object(raw), "native_metadata")
    row.only(frozenset({"native_abi", "matrix_groups", "packed_weight_bytes", "matrix_epilogue"}))
    if not row.flag("native_abi", True):
        raise ModelingError("native_abi_required")
    return NativeOpMetadata(
        packed_weight_bytes=_optional_integer(row, "packed_weight_bytes", 0),
        matrix_groups=_optional_integer(row, "matrix_groups"),
        matrix_epilogue=row.optional("matrix_epilogue", _matrix_epilogue),
    )


def _merge_alias(section: JsonObject, key: str, value: JsonValue, conflict: str) -> None:
    # Comparing nested JSON via Python equality would silently identify True with 1.
    if key in section and encode_json(section[key]) != encode_json(value):
        raise ModelingError(conflict)
    section[key] = value


def _canonical_runtime(runtime: JsonObject) -> JsonObject:
    """Bind legacy C7 declarations, leaving observed performance outside executable fields."""
    out = runtime.copy()
    row = WireFields(runtime, "runtime")
    legacy = WireFields(row.section("metadata"), "profiler_declaration")
    step = legacy.declared("profile_step")
    if step.present or legacy.declared("profiler_provenance").present:
        provenance = row.section("profiler_provenance").copy()
        for key, value in legacy.section("profiler_provenance").items():
            _merge_alias(provenance, key, value, f"conflicting_profiler_provenance:{key}")
        if step.present:
            _merge_alias(provenance, "profile_step", step.value, "conflicting_profiler_provenance:profile_step")
        out["profiler_provenance"] = provenance

    admission = row.section("admission").copy()
    for name in (
        "stage_e_admission_mode", "production_prediction", "diagnostic_mode", "diagnostic_gaps",
        "provenance_tier", "model_checkpoint_fingerprint", "effective_quant_class",
    ):
        entry = legacy.declared(name)
        if entry.present:
            _merge_alias(admission, name, entry.value, f"conflicting_profiler_admission:{name}")
    if admission:
        out["admission"] = admission

    speculative = row.section("speculative_input").copy()
    for source in (row, legacy):
        length = source.declared("draft_max_model_len")
        if length.present:
            _merge_alias(speculative, "draft_max_model_len", length.value,
                         "conflicting_profiler_draft_max_model_len")
    for alias, target in (
        ("spec_tokens", "num_speculative_tokens"), ("spec_method", "spec_method"),
        ("draft_mode", "draft_mode"), ("draft_proposal_tokens", "draft_proposal_tokens"),
    ):
        entry = legacy.declared(alias)
        if entry.present:
            _merge_alias(speculative, target, entry.value, f"conflicting_profiler_speculation:{target}")
    if speculative:
        out["speculative_input"] = speculative

    expansion = legacy.declared("hccl_op_expansion_mode")
    if expansion.present:
        mode = expansion.value
        if not isinstance(mode, str):
            raise ModelingError("invalid_expansion_mode")
        environment = row.section("environment").copy()
        if mode.strip().lower() not in ("", _ExpansionMode.UNSPECIFIED):
            _merge_alias(environment, "expansion_mode", mode, "conflicting_profiler_expansion_modes")
            out["environment"] = environment
    return out


def _canonical_c7(raw: JsonObject) -> JsonObject:
    if "runtime" not in raw:
        raise ModelingError("missing_runtime_section")
    WireFields(raw, "profiler_case").only(CASE_SECTIONS)
    runtime = wire_mapping(raw["runtime"], "missing_runtime_section")
    return {**raw, "runtime": _canonical_runtime(runtime)}


def canonical_profiler_case(document: CaseDocument) -> dict[str, PlainJsonValue]:
    """Project a detached wire document for callers that need the canonical C7 spelling."""
    raw = _canonical_c7(normalize_json_object(document))
    decode_runtime_parallel(wire_mapping(raw["runtime"], "invalid_runtime"))
    return plain_json_object(raw)


def read_profiler_case(document: CaseDocument) -> Case:
    """Decode both legacy and typed C7 exports in one pass through the Case schema."""
    return _bind_profiler_case(_canonical_c7(normalize_json_object(document))).case


@dataclass(frozen=True, slots=True)
class ProfilerExportReceipt:
    source: Slot[str]
    cell: Slot[str]
    hardware: Slot[str]
    model: Slot[str]
    production: bool
    admission: Slot[SimulationAdmissionMode]

    def to_wire(self, output: str, schema_version: str) -> dict[str, PlainJsonValue]:
        document: dict[str, PlainJsonValue] = {
            "output": output, "schema_version": schema_version,
            "source_kind": self.source.value if self.source.present else None,
            "cell_tag": self.cell.value if self.cell.present else None,
            "hardware": self.hardware.value if self.hardware.present else None,
            "model": self.model.value if self.model.present else None,
            "production_prediction": self.production,
            "stage_e_admission_mode": self.admission.value.value if self.admission.present else None,
        }
        if self.production and self.admission == Slot.of(SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE):
            document["predict_step_args"] = ["--admission-tier", "structural_probe"]
        return document


def decode_profiler_export(document: CaseDocument) -> ProfilerExportReceipt:
    """Validate the export before publication and retain just its CLI handoff evidence."""
    raw = _canonical_c7(normalize_json_object(document))
    case = _bind_profiler_case(raw).case
    admission = case.runtime.admission
    mode = admission.stage_e_admission_mode
    runtime = WireFields(wire_mapping(raw["runtime"], "invalid_runtime"), "runtime")
    provenance = WireFields(runtime.section("profiler_provenance"), "profiler_provenance")
    return ProfilerExportReceipt(
        source=provenance.optional("source_kind", _nonempty_text), cell=provenance.optional("cell_tag", _nonempty_text),
        hardware=provenance.optional("extracted_hardware", _nonempty_text),
        model=provenance.optional("extracted_model", _nonempty_text),
        production=admission.production_prediction and not admission.diagnostic_mode,
        admission=Slot.of(SimulationAdmissionMode(mode)) if mode else EMPTY_SLOT,
    )


class _ExpansionMode(StrEnum):
    UNSPECIFIED = "unspecified"


class _QuantMethod(StrEnum):
    AWQ = "awq"
    GPTQ = "gptq"


class _FfnKind(StrEnum):
    MOE = "moe"


class _SpeculationMethod(StrEnum):
    NONE = "none"


class _MeasurementBasis(StrEnum):
    DEVICE_ELAPSED = "device_elapsed"


class _ReplicaAxis(StrEnum):
    DATA_PARALLEL = "data_parallel"


class _MappingSchema(StrEnum):
    V1 = "mindie-profile-structure-mapping/1"


class _ComparisonStatus(StrEnum):
    COMPARED = "compared"


class _SolveTrack(StrEnum):
    TARGET = "target"


class _ExpansionOrigin(StrEnum):
    ENV_EXPLICIT = "env_explicit"


class _SelectionBasis(StrEnum):
    OBSERVED = "observed_window"
    DECLARED = "declared_scenario"


class _Scope(StrEnum):
    MODEL = "model"
    BODY = "body"


def _text_step(phase: str, scope: str, error: str) -> tuple[TextPhase, _Scope]:
    try:
        return TextPhase(phase), _Scope(scope)
    except ValueError as exc:
        raise ModelingError(error) from exc


def _profile_axis(axis: tuple[int, ...], name: str, count: int, minimum: int) -> tuple[int, ...]:
    if len(axis) not in (1, count):
        raise ModelingError(f"profile_step_{name}_must_match_sequences")
    if min(axis) < minimum:
        raise ModelingError(f"profile_step_invalid_{name}")
    return axis * count if len(axis) == 1 else axis


def _profile_request(step: ProfileStepEntry, dp: int) -> StepRequest:
    """Bind the already decoded sequence records. Do not round-trip through wire evidence."""
    if step.selection_basis not in tuple(_SelectionBasis):
        raise ModelingError("profile_step_invalid_selection_basis")
    if not step.phase or not step.scope:
        raise ModelingError("profile_step_invalid_phase_or_scope")
    count = len(step.sequences)
    if not count:
        raise ModelingError("profile_step_requires_active_sequences")
    query = _profile_axis(step.query_tokens, "query_tokens", count, 1)
    context = _profile_axis(step.context_tokens, "context_tokens", count, 0)
    assignment = {item.request_id: item.replica for item in step.replica_assignment}
    ids = {seq.request_id for seq in step.sequences}
    if len(ids) != count:
        raise ModelingError("profile_step_duplicate_request_id")
    if ids != assignment.keys() or len(step.replica_assignment) != count:
        raise ModelingError("profile_step_requires_replica_assignment_for_every_request")
    views: list[RequestView] = []
    groups: list[list[RequestView]] = [[] for _ in range(dp)]
    for seq, q, ctx in zip(step.sequences, query, context, strict=True):
        if seq.prefix_tokens > ctx:
            raise ModelingError(f"profile_step_sequence_prefix_exceeds_context:{seq.request_id}")
        replica = assignment[seq.request_id]
        if not 0 <= replica < dp:
            raise ModelingError(f"profile_step_replica_out_of_range:{replica}:dp={dp}")
        view = RequestView.create(
            request_id=seq.request_id, phase=step.phase, q_len=q, context=ctx,
            prefix_cache_key=seq.prefix_cache_key, prefix_generation=seq.prefix_generation,
            prompt_tokens=seq.prompt_tokens, prefix_tokens=seq.prefix_tokens,
            draft_prepare=False, draft_verify=seq.draft_proposal_tokens > 0,
            draft_proposal_tokens=seq.draft_proposal_tokens, draft_accepted_tokens=seq.draft_accepted_tokens,
            samples=seq.samples.value if seq.samples.present else step.phase == TextPhase.DECODE.value,
            media_encoded=seq.media_encoded,
        )
        views.append(view)
        groups[replica].append(view)
    media = step.media_tokens_per_sequence
    if media.present and media.value <= 0:
        raise ModelingError("profile_step_invalid_media_tokens")
    if step.phase == TextPhase.PREFILL.value and step.image_size_declared and not media.present:
        raise ModelingError("profile_step_processor_evidence_required")
    return StepRequest(
        phase=step.phase, scope=step.scope, tokens=max(query), context=max(context), requests=views,
        sequences=count if dp == 1 else tuple(map(len, groups)), chunk_id=step.chunk_id,
        requests_by_replica=tuple((rank, tuple(group)) for rank, group in enumerate(groups)),
        media_tokens_per_sequence=media,
    )


@dataclass(frozen=True, slots=True)
class _BoundProfilerDocument:
    case: Case
    requests: tuple[tuple[str, StepRequest], ...]


def _bind_profiler_case(raw: JsonObject) -> _BoundProfilerDocument:
    """An archive may omit step evidence. Every declared step must be replayable."""
    case = decode_case_document(raw)
    provenance = case.runtime.profiler_provenance
    if not provenance.present or not provenance.value.profile_step_geometry.present:
        return _BoundProfilerDocument(case, ())
    steps = provenance.value.profile_step_geometry.value.steps
    names: set[str] = set()
    requests: list[tuple[str, StepRequest]] = []
    for step in steps:
        if (len(steps) > 1 or step.step_id) and not step.step_id.strip():
            raise ModelingError("profile_step_id_required")
        if step.step_id in names:
            raise ModelingError(f"profile_step_duplicate_id:{step.step_id}")
        names.add(step.step_id)
        requests.append((step.step_id, _profile_request(step, case.runtime.parallel.dp)))
    return _BoundProfilerDocument(case, tuple(requests))


def decode_profiler_ingress(document: JsonValue) -> Slot[BoundProfilerCaseIngress]:
    """Discriminate launch documents from C7 before dispatching the predict command."""
    # Launch declarations use hardware and env. Either Case section commits
    # the input to C7 so a truncated capture cannot run as an ordinary launch.
    if not is_json_object(document) or ("machine" not in document and "runtime" not in document):
        return EMPTY_SLOT
    bound = _bind_profiler_case(_canonical_c7(document))
    reject_diagnostic_case(bound.case)
    if not bound.requests:
        raise ModelingError("step_geometry_required: supply --phase, --tokens, --context and --sequences")
    if len(bound.requests) != 1:
        raise ModelingError("profile_step_requires_--step-id:" + ",".join(name for name, _ in bound.requests))
    return Slot.of(BoundProfilerCaseIngress(bound.case, bound.requests[0][1]))


def _checkpoint_model(config: JsonObject) -> ModelSpec:
    from mindie_agent.sim.catalog.checkpoint_reader import (
        quant_spec_from_checkpoint_map,
        read_hf_quantization_config,
    )
    from mindie_agent.sim.catalog.model_facts import with_weight_facts

    resolved = decode_model(config)
    root = WireFields(config, "model")
    text = WireFields(root.section("text_config"), "text_config") if "text_config" in config else root
    if (
        text is not root and "quantization_config" in text.data and "quantization_config" in root.data
        and encode_json(text.data["quantization_config"]) != encode_json(root.data["quantization_config"])
    ):
        raise ModelingError("conflicting_checkpoint_quantization_config")
    source = text if "quantization_config" in text.data else root
    if "quantization_config" not in source.data or is_wire_null(source.data["quantization_config"]):
        return resolved
    declared = WireFields(source.section("quantization_config"), "quantization_config")
    if declared.text("quant_method") not in (_QuantMethod.AWQ, _QuantMethod.GPTQ):
        return resolved
    checkpoint = read_hf_quantization_config(config, checkpoint_id=resolved.name)
    recipe = quant_spec_from_checkpoint_map(checkpoint, base_config=config)
    return with_weight_facts(replace(
        resolved, quant=Slot.of(recipe), quantization=recipe.name,
        weight_dtype=recipe.weight_format, kv_dtype=recipe.kv_dtype,
    ))


def decode_checkpoint(model: CheckpointInput) -> ModelSpec:
    from mindie_agent.sim.catalog.loading import load_model

    match model:
        case ModelSpec():
            return model
        case Mapping():
            return _checkpoint_model(normalize_json_object(model))
        case str() | Path():
            key = str(model).removeprefix("https://huggingface.co/")
            if not key.strip():
                raise ModelingError("checkpoint_model_required")
            return load_model(key)
        case _:
            raise TypeError(f"unsupported_checkpoint_input:{type(model).__name__}")


def decode_advisor_checkpoint(document: CaseDocument) -> AdvisorCheckpointQuery:
    from mindie_agent.sim.catalog.loading import normalize_model

    row = WireFields(normalize_json_object(document), "checkpoint")
    row.only(_CHECKPOINT_FIELDS)
    if "model" not in row.data:
        raise ModelingError("checkpoint_model_required")
    parallel = decode_software(_runtime_declaration(row)).parallel
    model = row.data["model"]
    bound = decode_checkpoint(model) if isinstance(model, str) else _checkpoint_model(row.section("model"))
    return AdvisorCheckpointQuery(normalize_model(bound), parallel)


_CAPTURE_AXES = frozenset({"tp", "dp", "ep", "pp", "pcp", "cp", "dcp"})
_CAPTURE_FLAGS = frozenset({
    "sp", "enable_flashcomm1", "enable_force_eplb", "enable_chunked_prefill", "async_scheduling",
    "promote_dense_to_moe",
})
_CAPTURE_FIELDS = _CAPTURE_AXES | _CAPTURE_FLAGS | {
    "layers", "n_routed_experts", "num_experts_per_tok", "quant", "kv_cache_dtype",
    "pp_layer_partition", "graph_capture_mode", "enable_fused_mc2", "spec_method",
    "mtp_proposal_tokens", "mtp_acceptance_length", "draft_max_model_len", "prompt_tokens",
    "output_tokens", "concurrency", "prefix_tokens", "block_size", "max_model_len", "max_num_seqs",
    "max_num_batched_tokens", "prefix_cache_mode", "topology_preset", "admission_mode",
}


@dataclass(frozen=True, slots=True)
class CaptureReplayRequest:
    """Resolved model and the complete declaration shared by capture and C7 composition."""

    model: ModelSpec
    spec: SimulationSpec
    graph_capture_mode: str
    admission: Slot[SimulationAdmissionMode]


def _capture_model(base: ModelSpec, row: WireFields, *, export: bool) -> ModelSpec:
    from mindie_agent.sim.model_catalog import customize_model_spec
    from mindie_agent.sim.resolve.scenario import _apply_expert_model_overrides
    from mindie_agent.sim.spec import ExpertOverrides
    from mindie_agent.sim.spec.validation import opt_bool, opt_int

    layers = opt_int(row.data, "layers", "capture.layers")
    routed = opt_int(row.data, "n_routed_experts", "capture.n_routed_experts")
    top_k = opt_int(row.data, "num_experts_per_tok", "capture.num_experts_per_tok")
    promote = opt_bool(row.data, "promote_dense_to_moe", "capture.promote_dense_to_moe")
    if not export:
        if not any(is_set(item) for item in (layers, routed, top_k, promote)):
            return base
        # Replay reindexes the checkpoint’s layer plans and shared KV owners after pruning.
        return customize_model_spec(
            base, layers=layers if is_set(layers) else None,
            n_routed_experts=routed if is_set(routed) else None,
            num_experts_per_tok=top_k if is_set(top_k) else None,
            promote_dense_to_moe=promote is True,
        )
    already_moe = base.num_experts > 0 or any(
        plan.ffn == _FfnKind.MOE.value or plan.num_experts > 0 for plan in base.layer_plans
    )
    expert = ExpertOverrides(
        layers=layers, n_routed_experts=routed, num_experts_per_tok=top_k,
        promote_dense_to_moe=UNSET if already_moe else promote,
    )
    return _apply_expert_model_overrides(base, expert, [])


class _PrefixCacheMode(StrEnum):
    SHARED = "shared"
    NONE = "none"
    DISABLED = "disabled"


def _capture_workload(row: WireFields, *, export: bool) -> WorkloadSpec:
    from mindie_agent.sim.spec.validation import opt_bool, opt_int

    raw = row.data
    prompt = opt_int(raw, "prompt_tokens", "capture.prompt_tokens")
    output = opt_int(raw, "output_tokens", "capture.output_tokens")
    concurrency = opt_int(raw, "concurrency", "capture.concurrency")
    prefix = row.choice("prefix_cache_mode", tuple(_PrefixCacheMode)) if "prefix_cache_mode" in raw else ""
    return WorkloadSpec(
        prompt_tokens=resolve_or(prompt, 128) if export else prompt,
        output_tokens=resolve_or(output, 8) if export else output,
        concurrency=resolve_or(concurrency, 1) if export else concurrency,
        prefix_tokens=opt_int(raw, "prefix_tokens", "capture.prefix_tokens"),
        block_size=opt_int(raw, "block_size", "capture.block_size"),
        max_model_len=opt_int(raw, "max_model_len", "capture.max_model_len"),
        max_num_seqs=opt_int(raw, "max_num_seqs", "capture.max_num_seqs"),
        max_num_batched_tokens=opt_int(raw, "max_num_batched_tokens", "capture.max_num_batched_tokens"),
        chunked_prefill=opt_bool(raw, "enable_chunked_prefill", "capture.enable_chunked_prefill"),
        async_scheduling=opt_bool(raw, "async_scheduling", "capture.async_scheduling"),
        prefix_cache=prefix is _PrefixCacheMode.SHARED if prefix else UNSET,
    )


def decode_capture_request(
    model: CheckpointInput, hardware: str, options: CaseDocument, *, export: bool = False,
) -> CaptureReplayRequest:
    """Validate aliases, integer axes and mode tokens before any solver is called."""
    from mindie_agent.sim.prediction.structure import decode_parallel
    from mindie_agent.sim.spec import HardwareTarget, OptimizationSpec, SpeculationSpec
    from mindie_agent.sim.spec import ParallelSpec as SpecParallel
    from mindie_agent.sim.spec.override_codec import parse_graph_mode
    from mindie_agent.sim.spec.validation import (
        opt_bool,
        opt_int,
        opt_int_tuple,
        opt_str,
    )

    raw = normalize_json_object(options)
    row = WireFields(raw, "capture")
    row.only(_CAPTURE_FIELDS)
    for key, value in raw.items():
        if key in _CAPTURE_AXES and (type(value) is not int or value < 1):
            raise ModelingError(f"invalid_capture_parallelism:{key}")
        if key in _CAPTURE_FLAGS and type(value) is not bool:
            raise ModelingError(f"capture_boolean_required:{key}")
        # The profiler declares an unknown observation as null. Other options are omitted.
        if is_wire_null(value) and key != "mtp_acceptance_length":
            raise ModelingError(f"null_capture_field:{key}")
    axes = decode_parallel({key: raw[key] for key in _CAPTURE_AXES if key in raw}, prefix="capture")
    force_eplb = opt_bool(raw, "enable_force_eplb", "capture.enable_force_eplb")
    if force_eplb is True and axes.ep <= 1:
        raise ModelingError("force_eplb_requires_compatible_communicator")
    if export and is_set(force_eplb):
        raise ModelingError("capture_export_unsupported_option:enable_force_eplb")
    mode = row.text("graph_capture_mode", "none").strip().lower()
    admission = (
        Slot.of(SimulationAdmissionMode(row.text("admission_mode"))) if "admission_mode" in raw else EMPTY_SLOT
    )
    acceptance: Maybe[float] = (
        row.number("mtp_acceptance_length")
        if "mtp_acceptance_length" in raw and not is_wire_null(raw["mtp_acceptance_length"])
        else UNSET
    )
    acceptance_export: Maybe[float] = acceptance if export else UNSET
    acceptance_observed: Maybe[float] = UNSET if export else acceptance
    speculation = SpeculationSpec(
        method=opt_str(raw, "spec_method", "capture.spec_method"),
        proposal_tokens=opt_int(raw, "mtp_proposal_tokens", "capture.mtp_proposal_tokens"),
        draft_max_model_len=opt_int(raw, "draft_max_model_len", "capture.draft_max_model_len"),
        acceptance_length=acceptance_export,
        observed_acceptance_length=acceptance_observed,
    )
    # SpeculationSpec uses a custom constructor whose base initializer has no post-init hook.
    speculation.__post_init__()
    if speculation.proposal_tokens == 0 and is_set(speculation.method) and speculation.method != _SpeculationMethod.NONE.value:
        raise ModelingError("capture_zero_proposals_conflict_with_spec_method")
    workload = _capture_workload(row, export=export)
    bound = _capture_model(decode_checkpoint(model), row, export=export)
    spec = SimulationSpec(
        model=bound.name,
        hardware=HardwareTarget(
            sku=hardware, num_devices=axes.world_size,
            topology_preset=opt_str(raw, "topology_preset", "capture.topology_preset"),
        ),
        parallel=SpecParallel(
            tp=axes.tp, dp=axes.dp, ep=axes.ep, pp=axes.pp, pcp=axes.pcp, dcp=axes.dcp,
            sp=opt_bool(raw, "sp", "capture.sp"),
            pp_layer_partition=opt_int_tuple(raw, "pp_layer_partition", "capture.pp_layer_partition"),
        ),
        opt=OptimizationSpec(
            quant=opt_str(raw, "quant", "capture.quant"),
            kv_cache_dtype=opt_str(raw, "kv_cache_dtype", "capture.kv_cache_dtype"),
            graph_capture=parse_graph_mode(mode, "capture.graph_capture_mode"),
            fused_mc2=opt_int(raw, "enable_fused_mc2", "capture.enable_fused_mc2"),
            flashcomm1=opt_bool(raw, "enable_flashcomm1", "capture.enable_flashcomm1"),
            force_eplb=force_eplb,
        ),
        speculation=speculation, workload=workload,
        admission_tier=(
            "certified_shipping" if admission.present and admission.value == SimulationAdmissionMode.CERTIFIED_SHIPPING
            else "structural_probe"
        ),
    )
    return CaptureReplayRequest(bound, spec, mode, admission)


CalibrationModel: TypeAlias = str | Path | CaseDocument


@dataclass(frozen=True, slots=True)
class CalibrationHoldout:
    spec: SimulationSpec
    request: PrefillRequest | DecodeRequest
    scope: Literal["model", "body"]
    observed_us: float
    observation_sha256: str
    locator: str


@dataclass(frozen=True, slots=True)
class CalibrationOverlay:
    table: PrimitiveTable
    digest: str
    fitted_metrics: frozenset[str]


@dataclass(frozen=True, slots=True)
class CalibrationIngress:
    sku: str
    bundle_sha256: Slot[str]
    families: tuple[tuple[str, tuple[ParityPair, ...]], ...]
    holdouts: tuple[CalibrationHoldout, ...]
    observations_declared: bool
    overlay: Slot[CalibrationOverlay]
    warnings: tuple[str, ...]


def calibration_spec(
    model: CalibrationModel, sku: str, workload: WorkloadSpec, *, stack: Maybe[str],
    layers: Maybe[int], parallel: ParallelSpec, quant: Maybe[str] = UNSET,
) -> SimulationSpec:
    from mindie_agent.sim.spec import ExpertOverrides, HardwareTarget, OptimizationSpec, RuntimeEnv
    from mindie_agent.sim.spec import ParallelSpec as SpecParallel
    from mindie_agent.sim.spec.types import InlineModelConfig

    config: Maybe[InlineModelConfig] = UNSET
    if isinstance(model, (str, Path)):
        name = str(model)
    else:
        config = InlineModelConfig.from_mapping(model)
        name = config.name
    return SimulationSpec(
        model=name, model_config=config, hardware=HardwareTarget(sku=sku, num_devices=parallel.world_size),
        parallel=SpecParallel(
            tp=parallel.tp, dp=parallel.dp, pp=parallel.pp, ep=parallel.ep, pcp=parallel.pcp, dcp=parallel.dcp,
        ),
        env=RuntimeEnv(stack=stack), opt=OptimizationSpec(quant=quant), expert=ExpertOverrides(layers=layers),
        workload=workload, admission_tier="structural_probe",
    )


@dataclass(frozen=True, slots=True)
class _HoldoutGeometry:
    batch: int
    prompt: int
    output: int


def _holdout_geometry(row: WireFields) -> Slot[_HoldoutGeometry]:
    """Only an identified rank, representative replica and single step are comparable."""
    raw = row.data
    if "window" not in raw or not is_json_object(raw["window"]) or "step" not in raw or is_wire_null(raw["step"]):
        return EMPTY_SLOT
    window = row.section("window")
    if "start_ns" not in window or "end_ns" not in window:
        return EMPTY_SLOT
    start, end = window["start_ns"], window["end_ns"]
    if type(start) is not int or type(end) is not int or start < 0 or end <= start:
        return EMPTY_SLOT
    for name in ("rank_id", "replica_id"):
        if name not in raw:
            if name == "replica_id" and row.integer("dp", 1, minimum=1) == 1:
                continue
            return EMPTY_SLOT
        rank = raw[name]
        if not (type(rank) is int and rank == 0 or rank == "0"):
            return EMPTY_SLOT
    dimensions: list[int] = []
    for key, alias in (("batch_size", "sequences"), ("input_len", "prompt_tokens"), ("output_len", "output_tokens")):
        if key not in raw and alias not in raw:
            return EMPTY_SLOT
        value = raw[key] if key in raw else raw[alias]
        if key in raw and alias in raw and (type(raw[alias]) is not type(value) or raw[alias] != value):
            raise ModelingError(f"calibration_holdout_conflicting_dimensions:{key}:{alias}")
        if type(value) is not int or value <= 0:
            return EMPTY_SLOT
        dimensions.append(value)
    batch, prompt, output = dimensions
    return Slot.of(_HoldoutGeometry(batch, prompt, output))


def _decode_holdout(
    raw: JsonObject, model: CalibrationModel | None, sku: str, locator: str,
) -> CalibrationHoldout | str:
    from mindie_agent.sim.ir.bindings import canonical_sha256
    from mindie_agent.sim.prediction.structure import decode_parallel
    from mindie_agent.sim.spec.validation import opt_int, opt_str

    row = WireFields(raw, "holdout")
    measured = row.number("elapsed_span_ms") if "elapsed_span_ms" in raw and not is_wire_null(raw["elapsed_span_ms"]) else 0
    if row.text("measurement_basis") != _MeasurementBasis.DEVICE_ELAPSED or not row.flag("qualified", True) or measured <= 0:
        return f"holdout_device_elapsed_required:{locator}"
    geometry = _holdout_geometry(row)
    if not geometry.present:
        return f"holdout_step_geometry_required:{locator}"
    if row.text("hardware_sku", sku) != sku:
        raise ModelingError("calibration_holdout_sku_mismatch")
    if "model" in raw:
        declared = raw["model"]
        if not isinstance(declared, str) and not is_json_object(declared):
            raise ModelingError("calibration_holdout_invalid_model")
        model = declared
    if model is None:
        return f"holdout_model_required:{locator}"
    shape = geometry.value
    batch, prompt, output = shape.batch, shape.prompt, shape.output
    phase, scope = _text_step(
        row.text("phase"), row.text("scope", _Scope.MODEL), "calibration_holdout_phase_or_scope_invalid",
    )
    for key in ("stack", "layers", "quant"):
        if key in raw and is_wire_null(raw[key]):
            raise ModelingError(f"invalid_holdout_{key}")
    parallel = decode_parallel({key: raw[key] for key in _CAPTURE_AXES if key in raw}, prefix="holdout")
    spec = calibration_spec(
        model, sku, WorkloadSpec(prompt_tokens=prompt, output_tokens=output, concurrency=batch),
        stack=opt_str(raw, "stack", "holdout.stack"), layers=opt_int(raw, "layers", "holdout.layers"),
        parallel=parallel, quant=opt_str(raw, "quant", "holdout.quant"),
    )
    context = row.integer("context", prompt if phase is TextPhase.DECODE else 0)
    tokens = row.integer("tokens", 1 if phase is TextPhase.DECODE else prompt - context, minimum=1)
    if phase is TextPhase.DECODE and tokens != 1:
        raise ModelingError("calibration_holdout_decode_requires_single_token")
    request: PrefillRequest | DecodeRequest = (
        PrefillRequest(bs=batch, prompt_len=context + tokens, prefix_len=context)
        if phase is TextPhase.PREFILL else DecodeRequest(bs=batch, ctx=context)
    )
    return CalibrationHoldout(
        spec, request, scope.value, measured * 1000, canonical_sha256(raw), locator,
    )


def decode_calibration(
    bundle: CalibrationBundleInfo, model: CalibrationModel | None, observations: Sequence[CaseDocument],
) -> CalibrationIngress:
    """Open the sealed overlay once, before any admitted holdout reaches the compiler."""
    from mindie_agent.sim.calibration.bundle import load_bound_primitives
    from mindie_agent.sim.calibration.parity import device_pairs

    sku = bundle["target_sku"]
    if not sku:
        raise ModelingError("calibration_baseline_sku_required")
    warnings = list(bundle["warnings"])
    families = device_pairs(bundle, sku, warnings)
    table = load_bound_primitives(bundle)
    holdouts: list[CalibrationHoldout] = []
    for index, item in enumerate(observations):
        result = _decode_holdout(normalize_json_object(item), model, sku, f"observed_subgraphs[{index}]")
        if isinstance(result, str):
            warnings.append(result)
        else:
            holdouts.append(result)
    digest = bundle["bundle_sha256"]
    overlay: Slot[CalibrationOverlay] = EMPTY_SLOT
    if table is not None and holdouts:
        if not digest:
            raise ModelingError("calibration_holdout_requires_sealed_overlay")
        provenance = WireFields(table.to_envelope_dict(), "calibration").section("provenance")
        if "fitted_metrics" not in provenance or not isinstance(provenance["fitted_metrics"], list):
            raise ModelingError("calibration_fitted_metrics_required")
        metrics: set[str] = set()
        for metric in provenance["fitted_metrics"]:
            if not isinstance(metric, str) or not metric.strip():
                raise ModelingError("calibration_fitted_metrics_required")
            metrics.add(metric)
        overlay = Slot.of(CalibrationOverlay(table, digest, frozenset(metrics)))
    return CalibrationIngress(
        sku, Slot.of(digest) if digest is not None else EMPTY_SLOT,
        tuple((name, tuple(pairs)) for name, pairs in families.items()), tuple(holdouts),
        bool(observations), overlay, tuple(warnings),
    )


@dataclass(frozen=True, slots=True)
class ParitySummary:
    mape_pct: Slot[float]
    p90_ape_pct: Slot[float]
    signed_bias_pct: Slot[float]
    max_abs_diff_us: Slot[float]
    regression: bool


def decode_parity_summary(statistics: CaseDocument) -> ParitySummary:
    """Bind the public parity report for the calibration reconciliation summary."""
    row = WireFields(normalize_json_object(statistics), "parity")

    def metric(key: str) -> Slot[float]:
        if key not in row.data:
            raise ModelingError(f"missing_parity_metric:{key}")
        return EMPTY_SLOT if is_wire_null(row.data[key]) else Slot.of(row.number(key))

    if "regression_flag" not in row.data:
        raise ModelingError("missing_parity_regression_flag")
    return ParitySummary(
        metric("mape_pct"), metric("p90_ape_pct"), metric("signed_bias_pct"),
        metric("max_abs_diff_us"), row.flag("regression_flag"),
    )


_STRUCTURE_FIELDS = frozenset({
    "phase", "tokens", "context", "sequences", "scope", "draft_prepare", "admission_mode",
    "media_tokens_per_sequence", "expand_calls", "source", "replica_axis", "replicas",
})


def decode_structure_request(case: Case, options: CaseDocument) -> StructureRequest:
    return _structure_request(case, normalize_json_object(options))


def _structure_request(case: Case, raw: JsonObject) -> StructureRequest:
    from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, freeze_json

    row = WireFields(raw, "structure")
    row.only(_STRUCTURE_FIELDS)
    phase, scope = _text_step(
        row.text("phase", TextPhase.PREFILL.value), row.text("scope", _Scope.MODEL), "invalid_structure_step",
    )
    if "admission_mode" in raw:
        admission = SimulationAdmissionMode(row.text("admission_mode"))
    else:
        mode = case.runtime.admission.stage_e_admission_mode
        admission = SimulationAdmissionMode(mode) if mode else SimulationAdmissionMode.CERTIFIED_SHIPPING
    if row.text("replica_axis", "data_parallel") != _ReplicaAxis.DATA_PARALLEL:
        raise ModelingError("invalid_structure_replica_axis")
    replicas: Slot[tuple[int, ...]] = EMPTY_SLOT
    if "replicas" in raw:
        values = raw["replicas"]
        if not isinstance(values, list) or not values:
            raise ModelingError("invalid_structure_replicas")
        ranks: list[int] = []
        for rank in values:
            if type(rank) is not int or rank < 0 or rank in ranks:
                raise ModelingError("invalid_structure_replicas")
            ranks.append(rank)
        replicas = Slot.of(tuple(ranks))
    request = StepRequest(
        phase.value,
        tokens=row.integer("tokens", 1, minimum=1), context=row.integer("context"),
        sequences=row.integer("sequences", 1, minimum=1),
        scope=scope.value, draft_prepare=row.flag("draft_prepare"),
        admission_mode=admission,
        media_tokens_per_sequence=(
            Slot.of(row.integer("media_tokens_per_sequence", minimum=1))
            if "media_tokens_per_sequence" in raw else EMPTY_SLOT
        ),
    )
    return StructureRequest(
        request, replicas=replicas, expand_calls=row.flag("expand_calls", True),
        source=(
            Slot.of(FrozenJsonMapping({k: freeze_json(v) for k, v in row.section("source").items()}))
            if "source" in raw else EMPTY_SLOT
        ),
    )


@dataclass(frozen=True, slots=True)
class StructureManifest:
    graph_id: str
    execution: dict[str, PlainJsonValue]
    document: dict[str, PlainJsonValue]
    compiled: Slot[FrontendCompiledStep]
    targets: dict[str, dict[str, PlainJsonValue]]
    occurrences: dict[str, OccurrenceKey]


@dataclass(frozen=True, slots=True)
class BoundCohort:
    target_ids: tuple[str, ...]
    signature: str
    event_count: int
    declared_instances: int
    physical_work: PlainJsonValue
    output: accuracy._Report


@dataclass(frozen=True, slots=True)
class CohortWindow:
    cohorts: tuple[BoundCohort, ...]
    output: dict[str, PlainJsonValue]


@dataclass(frozen=True, slots=True)
class CohortIngress:
    manifest: StructureManifest
    windows: tuple[CohortWindow, ...]
    structure_source: PlainJsonValue
    coverage: dict[str, PlainJsonValue]


@dataclass(frozen=True, slots=True)
class CohortOutcome:
    status: str
    timings_us: Slot[tuple[float, float]]
    output: accuracy._Report


def _report_fields(record: dict[str, PlainJsonValue], keys: tuple[str, ...]) -> dict[str, PlainJsonValue]:
    """The report schema emits explicit JSON nulls for unavailable observations."""
    projected: dict[str, PlainJsonValue] = dict.fromkeys(keys)
    projected.update((key, record[key]) for key in keys if key in record)
    return projected


def _bind_cohort(
    case: Case, manifest: StructureManifest, window: dict[str, PlainJsonValue], cohort: dict[str, PlainJsonValue],
) -> BoundCohort:
    from mindie_agent.sim import cohort_accuracy as accuracy

    if "rank_id" not in window:
        raise ModelingError("cohort_window_missing_rank_id")
    for field in ("event_count", "declared_instance_count"):
        if field not in cohort or type(cohort[field]) is not int:
            raise ModelingError(f"cohort_invalid_{field}")
    if "target_ids" not in cohort or not isinstance(cohort["target_ids"], list) or not all(
        isinstance(key, str) for key in cohort["target_ids"]
    ):
        raise ModelingError("cohort_target_ids_unknown_or_duplicated")
    selected = accuracy._check_cohort(cohort, window, manifest.document, manifest.targets)
    accuracy._check_symmetric_hardware(case, cohort)
    ids = tuple(accuracy._string(node["node_id"]) for node in selected)
    observed = _report_fields(cohort, (
        "event_count", "complete_event_count", "clipped_event_count", "duration_ns",
        "activity_sum_ns", "complete_activity_sum_ns", "busy_union_ns", "status_counts",
    ))
    output: accuracy._Report = {
        **cohort, "occurrence_binding_implied": False, "observed": observed,
        "prediction": None, "comparison": None,
    }
    return BoundCohort(
        ids, accuracy._string(cohort["physical_signature"]), accuracy._integer(cohort["event_count"]),
        accuracy._integer(cohort["declared_instance_count"]), cohort["physical_work_per_instance"], output,
    )


def decode_cohorts(
    case: Case, document: CaseDocument, regenerate: Callable[[StructureRequest], StructureManifest],
) -> CohortIngress:
    """Authenticate the execution and all target bindings before consulting any timings."""
    from mindie_agent.sim import cohort_accuracy as accuracy

    raw = normalize_json_object(document)
    row = WireFields(raw, "cohort")
    if row.text("schema_version") != _MappingSchema.V1:
        raise ModelingError("expected_profiler_structure_mapping_report")
    execution = row.section("declared_execution")
    if not {"phase", "tokens", "context", "sequences", "scope"} <= execution.keys():
        raise ModelingError("cohort_report_lacks_execution_geometry")
    request = _structure_request(case, execution)
    manifest = regenerate(request)
    if manifest.graph_id != row.text("graph_id"):
        raise ModelingError("cohort_case_graph_id_mismatch:regenerate_mapping_for_this_case")
    if "observed_phase" in raw and not is_wire_null(raw["observed_phase"]) and raw["observed_phase"] != request.step.phase:
        raise ModelingError("cohort_observed_phase_mismatch")
    if not manifest.compiled.present:
        raise ModelingError("cohort_comparison_requires_expanded_calls")
    report = plain_json_object(raw)
    if "windows" not in report or not isinstance(report["windows"], list):
        raise ModelingError("cohort_report_missing_windows")
    windows: list[CohortWindow] = []
    count = 0
    for window in report["windows"]:
        if not is_plain_object(window) or "cohorts" not in window or not isinstance(window["cohorts"], list):
            raise ModelingError("cohort_window_missing_cohorts")
        count += len(window["cohorts"])
        if count > accuracy.MAX_COHORTS:
            raise ModelingError("cohort_comparison_exceeds_10000_groups")
        cohorts: list[BoundCohort] = []
        for cohort in window["cohorts"]:
            if not is_plain_object(cohort):
                raise ModelingError("invalid_cohort_record")
            cohorts.append(_bind_cohort(case, manifest, window, cohort))
        windows.append(CohortWindow(tuple(cohorts), {k: v for k, v in window.items() if k != "cohorts"}))
    coverage = _report_fields(report, (
        "event_window_count", "status_counts", "cohort_event_window_count", "cohort_status", "cohort_event_fraction",
    ))
    source = None
    if "structure_source" in report:
        source = report["structure_source"]
    return CohortIngress(manifest, tuple(windows), source, coverage)


def encode_cohort_outcome(cohort: BoundCohort, duration_ms: Slot[float]) -> CohortOutcome:
    """Use the published cohort accuracy schema and extract only its scored timing pair."""
    from mindie_agent.sim import cohort_accuracy as accuracy

    output = cohort.output.copy()
    if duration_ms.present:
        first = cohort.target_ids[0]
        prediction: accuracy._Report = {
            "boundary": "semantic_device_program", "representative_target_id": first,
            "representative_operator_ids": [first], "single_device_program": True,
            "representative_selection_basis": "equal_physical_signature_and_elapsed_ns",
            "per_call_ms": duration_ms.value, "physical_work_per_instance": cohort.physical_work,
            "observed_call_count_total_ms": duration_ms.value * cohort.event_count,
            "per_declared_step_ms": duration_ms.value * cohort.declared_instances,
        }
        status, reason, comparison = accuracy._comparison(output, prediction)
        output.update(status=status, reason=reason, prediction=prediction, comparison=comparison)
    else:
        status = "prediction_failed"
        output.update(status=status, reason="cohort_distinct_execution_costs")
    fields = accuracy.accuracy_fields(output)
    output.update(fields)
    timings: Slot[tuple[float, float]] = EMPTY_SLOT
    if status == _ComparisonStatus.COMPARED.value:
        timings = Slot.of((
            accuracy._number(fields["predicted_per_call_us"]), accuracy._number(fields["observed_per_call_us"]),
        ))
    return CohortOutcome(status, timings, output)


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    env: ResolvedHardwareEnv
    preset: Slot[str]
    peaks: tuple[tuple[str, float], ...]
    hbm_bytes_per_s: float
    dies_per_package: int
    num_nics: int
    aicpu_count: int
    l2_bytes: int
    evidence_basis: str
    calibrated: bool


def decode_hardware_profile(sku: str, declaration: JsonObject, *, calibrated: bool = False) -> HardwareProfile:
    """Read catalog declarations once, retaining zero counts and empty optional evidence."""
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env

    profile = WireFields(declaration, "hardware")
    device = WireFields(profile.section("device"), "device")
    rates = WireFields(device.section("rates"), "rates")
    buffers = WireFields(device.section("buffers"), "buffers")
    peaks = WireFields(device.section("compute_peaks"), "compute_peaks")
    source = WireFields(profile.section("source"), "source")
    calibration = WireFields(source.section("calibration"), "calibration")
    preset: Slot[str] = EMPTY_SLOT
    if "default_topology_preset" in declaration:
        name = profile.text("default_topology_preset")
        if not name.strip():
            raise ModelingError("invalid_hardware_default_topology_preset")
        preset = Slot.of(name)
    if not peaks.data or "hbm" not in rates.data:
        raise ModelingError(f"hardware_profile_missing_rates:{sku}")
    return HardwareProfile(
        env=resolve_hardware_env(sku, topology_preset=preset.text_or(), mode="disabled"),
        preset=preset, peaks=tuple((key, peaks.number(key)) for key in peaks.data),
        hbm_bytes_per_s=rates.number("hbm"), dies_per_package=profile.integer("dies_per_package", 1, minimum=1),
        num_nics=profile.integer("num_nics"), aicpu_count=device.integer("aicpu_count"),
        l2_bytes=buffers.integer("l2"), evidence_basis=calibration.text("rate_provenance", "declared"),
        calibrated=calibrated,
    )


def decode_calibrated_skus(manifest: JsonObject) -> frozenset[str]:
    tables = WireFields(manifest, "manifest").section("tables")
    return frozenset(
        sku for sku, value in tables.items()
        if WireFields(wire_mapping(value, f"invalid_primitive_table:{sku}"), "table").flag("calibrated")
    )


@dataclass(frozen=True, slots=True)
class SimulationOptions:
    devices: Slot[int]
    batch: Slot[int]
    workload: WorkloadSpec
    opt: OptimizationSpec
    expert: ExpertOverrides


def decode_simulation_options(options: Mapping[str, _WireInput]) -> SimulationOptions:
    """Keep dynamic batch size separate from the scenario's steady concurrency."""
    from mindie_agent.sim.spec import ExpertOverrides, OptimizationSpec
    from mindie_agent.sim.spec.validation import opt_int, opt_str

    raw = normalize_json_object(options)
    row = WireFields(raw, "simulation")
    row.only(frozenset({
        "num_devices", "batch_size", "prompt_tokens", "output_tokens", "concurrency", "layers", "quant",
    }))
    for name, value in raw.items():
        if is_wire_null(value):
            raise ModelingError(f"null_simulation_option:{name}")
    return SimulationOptions(
        devices=Slot.of(row.integer("num_devices", minimum=1)) if "num_devices" in raw else EMPTY_SLOT,
        batch=Slot.of(row.integer("batch_size", minimum=1)) if "batch_size" in raw else EMPTY_SLOT,
        workload=WorkloadSpec(
            prompt_tokens=opt_int(raw, "prompt_tokens", "workload.prompt_tokens"),
            output_tokens=opt_int(raw, "output_tokens", "workload.output_tokens"),
            concurrency=opt_int(raw, "concurrency", "workload.concurrency"),
        ),
        opt=OptimizationSpec(quant=opt_str(raw, "quant", "opt.quant")),
        expert=ExpertOverrides(layers=opt_int(raw, "layers", "expert.layers")),
    )


def _spec_identity(model: JsonObject) -> tuple[str, Maybe[InlineModelConfig]]:
    from mindie_agent.sim.spec.types import InlineModelConfig

    if "layer_plans" in model:
        raise ModelingError("resolved_model_requires_bound_case")
    row = WireFields(model, "model")
    if "hf_config" in model:
        hf = wire_mapping(model["hf_config"], "invalid_sim_hf_config")
    else:
        hf = model
    if {"model_type", "architectures", "text_config"}.intersection(hf):
        config = InlineModelConfig.from_mapping(hf)
        return config.name, config
    names = tuple(row.text(key) for key in ("catalog_key", "model_catalog_key", "preset", "name") if key in model)
    if not names or not all(name.strip() for name in names):
        raise ModelingError("sim_model_identity_required")
    if len(set(names)) != 1:
        raise ModelingError("sim_model_identity_conflict")
    return names[0], UNSET


def _apply_simulation_options(spec: SimulationSpec, options: SimulationOptions) -> SimulationSpec:
    if options.devices.present:
        spec = spec.with_hardware(num_devices=options.devices.value)
    if is_set(options.opt.quant):
        spec = spec.with_opt(quant=options.opt.quant)
    if is_set(options.expert.layers):
        spec = replace(spec.with_expert(layers=options.expert.layers), admission_tier="counterfactual_hypothesis")
    wl = options.workload
    if wl != WorkloadSpec():
        spec = spec.with_workload(
            prompt_tokens=wl.prompt_tokens if is_set(wl.prompt_tokens) else spec.workload.prompt_tokens,
            output_tokens=wl.output_tokens if is_set(wl.output_tokens) else spec.workload.output_tokens,
            concurrency=wl.concurrency if is_set(wl.concurrency) else spec.workload.concurrency,
        )
    return spec


_LAUNCH_AXIS_NAMES = MappingProxyType({
    "tensor_parallel_size": "tp", "data_parallel_size": "dp", "pipeline_parallel_size": "pp",
    "expert_parallel_size": "ep", "ep_size": "ep", "prefill_context_parallel_size": "pcp",
    "decode_context_parallel_size": "dcp",
})
_LAUNCH_AXES = _CAPTURE_AXES | frozenset(_LAUNCH_AXIS_NAMES) | {"sp"}
_CHECKPOINT_FIELDS = CASE_SECTIONS | _LAUNCH_AXES | {"parallel", "d_parallel"}


def _parallel_options(root: WireFields) -> JsonObject:
    """Merge external flat and nested declarations before the launch parser consumes them."""
    flat = {k: root.data[k] for k in root.data.keys() & _LAUNCH_AXES}
    parallel: JsonObject = {}
    for section in (flat, root.section("parallel"), root.section("d_parallel")):
        for key, value in section.items():
            _merge_alias(parallel, key, value, f"parallel.{key}_conflict")
    for alias, name in _LAUNCH_AXIS_NAMES.items():
        if alias in parallel:
            _merge_alias(parallel, name, parallel.pop(alias), f"parallel.{name}_conflict")
    return parallel


def _runtime_declaration(root: WireFields) -> JsonObject:
    """Keep the same rank lattice for a checkpoint projection and its simulation."""
    runtime = root.section("runtime").copy()
    options = _parallel_options(root)
    if "sp" in options:
        _merge_alias(runtime, "sequence_parallel", options.pop("sp"), "conflicting_runtime_alias:sp")
    if options:
        parallel = WireFields(runtime, "runtime").section("parallel").copy()
        for name, value in options.items():
            _merge_alias(parallel, name, value, f"runtime.parallel.{name}_conflict")
        runtime["parallel"] = parallel
    return runtime


def _launch_declaration(root: WireFields) -> JsonObject:
    parallel = _parallel_options(root)
    if not parallel:
        return root.data
    row = WireFields(parallel, "launch.parallel")
    row.only(_CAPTURE_AXES | {"sp"})
    row.flag("sp")
    raw = {k: v for k, v in root.data.items() if k not in _LAUNCH_AXES and k != "d_parallel"}
    raw["parallel"] = parallel
    decode_runtime_parallel({**raw, "parallel": {k: v for k, v in parallel.items() if k != "sp"}})
    return raw


def _spec_declaration(raw: JsonObject, sku: str | None) -> SimulationSpec:
    from mindie_agent.sim.spec import HardwareTarget, from_launch
    from mindie_agent.sim.spec import ParallelSpec as SpecParallel

    root = WireFields(raw, "simulation")
    if "model" in raw and is_json_object(raw["model"]):
        name, config = _spec_identity(root.section("model"))
    elif "model" in raw and ("machine" in raw or "runtime" in raw):
        name, config = root.text("model"), UNSET
    elif {"model_type", "architectures", "text_config", "hf_config", "catalog_key"}.intersection(raw):
        name, config = _spec_identity(raw)
    else:
        # Preserve the launch parser as the authority for process argv and stack options.
        spec, _ = from_launch(
            _launch_declaration(root), hardware=sku if sku is not None else UNSET,
            admission_tier="structural_probe",
        )
        return spec
    machine = WireFields(root.section("machine"), "machine")
    runtime = decode_software(_runtime_declaration(root))
    axes = runtime.parallel
    sp = runtime.sharding_overrides.sp_enabled
    hardware_sku = machine.text("sku", "Ascend910_9362") if sku is None else sku
    return SimulationSpec(
        model=name, model_config=config,
        hardware=HardwareTarget(
            sku=hardware_sku, num_devices=machine.integer("num_devices", axes.world_size, minimum=1),
        ),
        parallel=SpecParallel(
            tp=axes.tp, dp=axes.dp, ep=axes.ep, pp=axes.pp, pcp=axes.pcp, dcp=axes.dcp,
            sp=sp.value if sp.present else UNSET,
        ),
        admission_tier="structural_probe",
    )


def decode_simulation_spec(
    declaration: SimulationSpec | CalibrationModel, sku: str | None, options: SimulationOptions,
) -> SimulationSpec:
    from mindie_agent.sim.spec import HardwareTarget

    match declaration:
        case SimulationSpec():
            spec = declaration.with_hardware(sku=sku) if sku is not None else declaration
        case Mapping():
            spec = _spec_declaration(normalize_json_object(declaration), sku)
        case str() | Path():
            spec = SimulationSpec(
                model=str(declaration), hardware=HardwareTarget(sku="Ascend910_9362" if sku is None else sku),
                admission_tier="structural_probe",
            )
        case _:
            raise TypeError(f"unsupported_simulation_input:{type(declaration).__name__}")
    return _apply_simulation_options(spec, options)


def decode_efficiency_target(
    declaration: _WireInput,
    sku: str | None, options: SimulationOptions,
) -> SimulationSpec | Case:
    from mindie_agent.sim.resolve import ResolvedScenario
    from mindie_agent.sim.resolve.deployment import resolve_deployment
    from mindie_agent.sim.resolve.scenario import resolve_bound_scenario

    match declaration:
        case Case():
            return declaration
        case ResolvedScenario():
            return resolve_deployment(declaration).as_case()
        case ModelSpec():
            if sku is None:
                raise ModelingError("bound_model_requires_hardware_sku")
            spec = decode_simulation_spec(declaration.name, sku, options)
            return resolve_deployment(resolve_bound_scenario(spec, declaration)).as_case()
        case Mapping():
            document = normalize_json_object(declaration)
            if {"machine", "model", "runtime", "workload"} <= document.keys():
                return _bind_profiler_case(_canonical_c7(document)).case
            return _apply_simulation_options(_spec_declaration(document, sku), options)
        case SimulationSpec() | str() | Path():
            return decode_simulation_spec(declaration, sku, options)
        case _:
            raise TypeError(f"unsupported_efficiency_input:{type(declaration).__name__}")


@runtime_checkable
class _Budget(SolveBudgetController, Protocol):
    """Native calls may supply a controller. It is never deserialized from JSON."""


@dataclass(frozen=True, slots=True)
class EfficiencyQuery:
    phase: Phase
    scope: Slot[Literal["model", "body"]]
    tokens: Slot[int]
    context: Slot[int]
    sequences: Slot[int | tuple[int, ...]]

    def to_wire(self) -> JsonObject:
        out: JsonObject = {"phase": self.phase}
        if self.scope.present:
            out["scope"] = self.scope.value
        if self.tokens.present:
            out["tokens"] = self.tokens.value
        if self.context.present:
            out["context"] = self.context.value
        if self.sequences.present:
            count = self.sequences.value
            out["sequences"] = count if isinstance(count, int) else list(count)
        return out


def _efficiency_query(value: JsonValue, path: str) -> EfficiencyQuery:
    from typing import get_args

    from mindie_agent.sim.schema.step import Phase

    row = WireFields(wire_mapping(value, "invalid_efficiency_options"), path)
    row.only(frozenset({"phase", "tokens", "context", "sequences", "scope"}))
    phases: tuple[Phase, ...] = get_args(Phase)
    scopes: tuple[Literal["model", "body"], ...] = ("model", "body")
    sequences: Slot[int | tuple[int, ...]] = EMPTY_SLOT
    if "sequences" in row.data:
        counts = row.data["sequences"]
        if isinstance(counts, list):
            if not counts or any(type(i) is not int or i < 0 for i in counts):
                raise ModelingError("invalid_efficiency_sequences")
            group = tuple(i for i in counts if type(i) is int)
            if not sum(group):
                raise ModelingError("invalid_efficiency_sequences")
            sequences = Slot.of(group)
        else:
            sequences = Slot.of(row.integer("sequences", minimum=1))
    return EfficiencyQuery(
        row.choice("phase", phases), Slot.of(row.choice("scope", scopes)) if "scope" in row.data else EMPTY_SLOT,
        Slot.of(row.integer("tokens", minimum=1)) if "tokens" in row.data else EMPTY_SLOT,
        Slot.of(row.integer("context")) if "context" in row.data else EMPTY_SLOT, sequences,
    )


@dataclass(frozen=True, slots=True)
class PinnedAxes:
    entries: tuple[tuple[str, int], ...]


def _pinned(value: JsonValue, path: str) -> PinnedAxes:
    row = WireFields(wire_mapping(value, f"invalid_pinned_parallel:{path}"), path)
    row.only(frozenset({"tp", "dp", "ep", "pp", "pcp", "cp", "dcp"}))
    axes = {name: row.integer(name, minimum=1) for name in row.data}
    if "cp" in axes:
        if "dcp" in axes and axes["cp"] != axes["dcp"]:
            raise ModelingError(f"{path}.cp_dcp_conflict")
        axes["dcp"] = axes.pop("cp")
    return PinnedAxes(tuple(axes.items()))


def _solve_model(declaration: CalibrationModel) -> str | InlineModelConfig:
    from mindie_agent.core.outcome import PreconditionError
    from mindie_agent.sim.spec.types import InlineModelConfig

    if isinstance(declaration, (str, Path)):
        if not str(declaration).strip():
            raise ModelingError("solve_model_name_required")
        return str(declaration)
    raw = normalize_json_object(declaration)
    projection = WireFields(raw, "model").section("sim_config_projection")
    if "hf_config" in projection:
        config = wire_mapping(projection["hf_config"], "invalid_sim_hf_config")
        if "model_type" in raw and encode_json(raw["model_type"]) != encode_json(
            WireFields(config, "hf_config").text("model_type")
        ):
            raise ModelingError("conflicting_sim_config_projection")
        return InlineModelConfig.from_mapping(config)
    if "model_type" in raw:
        return InlineModelConfig.from_mapping(raw)
    raise PreconditionError(
        "SIM_RESOLVED_MODEL_INPUT_UNSUPPORTED",
        "The solver needs an HF architecture in the inline model declaration",
        "Pass a catalog ID, a checkpoint path, or an HF config with model_type.",
    )


def _nonempty_text(value: JsonValue, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(f"nonempty_string_required:{path}")
    return value


def _solve_bool(value: JsonValue, path: str) -> bool:
    if type(value) is not bool:
        raise ModelingError(f"boolean_required:{path}")
    return value


def _solve_quant(value: JsonValue, path: str) -> str | JsonObject:
    if isinstance(value, str):
        return _nonempty_text(value, path)
    return wire_mapping(value, "invalid_solve_quantization")


def _solve_labels(row: WireFields, name: str) -> tuple[str, ...]:
    if name not in row.data:
        return ()
    labels = row.data[name]
    if not isinstance(labels, list):
        raise ModelingError(f"sequence_required:solve.{name}")
    return tuple(_nonempty_text(entry, name) for entry in labels)


def _solve_jobs(value: JsonValue, path: str) -> int | str:
    if isinstance(value, str):
        return _nonempty_text(value, path)
    if type(value) is not int or value < 1:
        raise ModelingError("invalid_jobs")
    return value


def _solve_pooling(value: JsonValue, path: str) -> str | bool:
    return value if type(value) is bool else _nonempty_text(value, path)


def _optional_integer(row: WireFields, key: str, minimum: int = 1) -> Slot[int]:
    if key not in row.data or is_wire_null(row.data[key]):
        return EMPTY_SLOT
    return Slot.of(row.integer(key, minimum=minimum))


def _optional_number(row: WireFields, key: str) -> Slot[float]:
    if key not in row.data or is_wire_null(row.data[key]):
        return EMPTY_SLOT
    return Slot.of(row.number(key))


@dataclass(frozen=True, slots=True)
class DeploymentSolveRequest:
    model: str | InlineModelConfig
    sku: str
    stack: str
    deployment_mode: str
    calibration_bundle: Slot[Path | str | JsonObject]
    allow_cross_sku_overlay: bool
    render_launch: bool
    topology_preset: Slot[str]
    admission_mode: SimulationAdmissionMode
    mode: str
    num_devices: Slot[int]
    prompt_tokens: Slot[int]
    output_tokens: Slot[int]
    tpot_slo_ms: Slot[float]
    ttft_slo_ms: Slot[float]
    itl_slo_ms: Slot[float]
    mtp_tokens: Slot[int]
    mtp_accept: Slot[float]
    kv_pooling: Slot[str | bool]
    quant: Slot[str | JsonObject]
    kv_cache_dtype: Slot[str]
    indexer_kv_dtype: Slot[str]
    ranks_per_node: Slot[int]
    layers: Slot[int]
    max_sequences_per_dp: Slot[int]
    ablate_prs: bool
    pool_dram_ratio: Slot[float]
    pool_ssd_ratio: float
    pool_prefix_hit_ratio: float
    ddr_bw_gbps: Slot[float]
    ssd_bw_gbps: Slot[float]
    kv_transfer_bw_gbps: Slot[float]
    kv_transfer_bytes_per_s: Slot[float]
    max_concurrency: Slot[int]
    arrival_rps: Slot[float]
    first_token_boundary: FirstTokenCommitBoundary
    budget_s: Slot[float]
    deadline_monotonic: Slot[Deadline | float]
    pinned_parallel: Slot[PinnedAxes]
    pinned_prefill_parallel: Slot[PinnedAxes]
    pinned_decode_parallel: Slot[PinnedAxes]
    raw_eager: bool
    optimizations: tuple[str, ...]
    exclude_optimizations: tuple[str, ...]
    compare_track: Slot[str]
    target_track: Slot[str]
    allow_unbound_formula: Slot[bool]
    primitive_table: Slot[PrimitiveTable]
    granted_workers: Slot[int]
    jobs: Slot[int | str]
    budget_controller: Slot[SolveBudgetController]
    efficiency_options: Slot[EfficiencyQuery]
    launch_runtime_binding: Slot[JsonObject]


_SOLVE_FIELDS = wire_field_names(DeploymentSolveRequest) - {"model"} | {
    "hardware", "deployment", "runtime_stack", "stack_representable_only",
}


def decode_deployment_request(
    model: CalibrationModel, options: Mapping[str, _WireInput], *, default_stack: str,
) -> DeploymentSolveRequest:
    """Bind declared wire inputs and accept native solver collaborators only in their named slots."""
    from mindie_agent.sim.primitives.schema import PrimitiveTable

    remaining = dict(options)
    for name in ("xlsx_path", "trace_path", "artifact_writer"):
        if remaining.pop(name, None) is not None:
            raise ModelingError("read_only_deployment_solve_disallows_artifacts")
    budget = remaining.pop("budget_controller", None)
    if budget is not None and not isinstance(budget, _Budget):
        raise ModelingError("invalid_solve_budget_controller")
    primitives = remaining.pop("primitive_table", None)
    if primitives is not None and not isinstance(primitives, PrimitiveTable):
        raise ModelingError("invalid_solve_primitive_table")
    bundle = remaining.pop("calibration_bundle", None)
    calibration: Slot[Path | str | JsonObject] = EMPTY_SLOT
    if isinstance(bundle, (str, Path)):
        if not str(bundle).strip():
            raise ModelingError("empty_calibration_bundle")
        calibration = Slot.of(bundle)
    elif bundle is not None:
        calibration = Slot.of(normalize_json_object(bundle, path="solve.calibration_bundle"))
    deadline: Slot[Deadline | float] = EMPTY_SLOT
    if "deadline_monotonic" in remaining and isinstance(native := remaining["deadline_monotonic"], Deadline):
        deadline = Slot.of(native)
        del remaining["deadline_monotonic"]
    raw = normalize_json_object(remaining, path="solve")
    row = WireFields(raw, "solve")
    row.only(_SOLVE_FIELDS)
    if not deadline.present:
        deadline = _optional_number(row, "deadline_monotonic")
    if "stack_representable_only" in raw:
        row.flag("stack_representable_only")
    sku = row.alias_text("sku", "hardware", "Ascend910_9362")
    stack = row.alias_text("stack", "runtime_stack", default_stack)
    deployment = row.alias_text("deployment_mode", "deployment", "colocated")
    if not sku.strip() or not stack.strip():
        raise ModelingError("solve_sku_and_stack_required")
    bound = _solve_model(model)
    layers = _optional_integer(row, "layers")
    allow = row.optional("allow_unbound_formula", _solve_bool)
    track = row.optional("target_track", _nonempty_text)
    if "admission_mode" in raw:
        admission = SimulationAdmissionMode(row.text("admission_mode"))
    elif (
        not isinstance(bound, str) or Path(bound).expanduser().exists()
        or allow.value_or(False) or track.text_or() == _SolveTrack.TARGET or layers.present
    ):
        admission = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    else:
        admission = SimulationAdmissionMode.CERTIFIED_SHIPPING
    boundary: tuple[FirstTokenCommitBoundary, ...] = ("prefill_commit", "post_handoff_commit")
    return DeploymentSolveRequest(
        model=bound, sku=sku, stack=stack, deployment_mode=deployment, calibration_bundle=calibration,
        allow_cross_sku_overlay=row.flag("allow_cross_sku_overlay"), render_launch=row.flag("render_launch"),
        topology_preset=row.optional("topology_preset", _nonempty_text), admission_mode=admission,
        mode=row.text("mode", "modeling"), num_devices=_optional_integer(row, "num_devices"),
        prompt_tokens=_optional_integer(row, "prompt_tokens"), output_tokens=_optional_integer(row, "output_tokens"),
        tpot_slo_ms=_optional_number(row, "tpot_slo_ms"), ttft_slo_ms=_optional_number(row, "ttft_slo_ms"),
        itl_slo_ms=_optional_number(row, "itl_slo_ms"), mtp_tokens=_optional_integer(row, "mtp_tokens", 0),
        mtp_accept=_optional_number(row, "mtp_accept"),
        kv_pooling=row.optional("kv_pooling", _solve_pooling) if "kv_pooling" in raw else Slot.of("auto"),
        quant=row.optional("quant", _solve_quant), kv_cache_dtype=row.optional("kv_cache_dtype", _nonempty_text),
        indexer_kv_dtype=row.optional("indexer_kv_dtype", _nonempty_text),
        ranks_per_node=_optional_integer(row, "ranks_per_node"), layers=layers,
        max_sequences_per_dp=_optional_integer(row, "max_sequences_per_dp"), ablate_prs=row.flag("ablate_prs"),
        pool_dram_ratio=_optional_number(row, "pool_dram_ratio"), pool_ssd_ratio=row.number("pool_ssd_ratio"),
        pool_prefix_hit_ratio=row.number("pool_prefix_hit_ratio"), ddr_bw_gbps=_optional_number(row, "ddr_bw_gbps"),
        ssd_bw_gbps=_optional_number(row, "ssd_bw_gbps"),
        kv_transfer_bw_gbps=_optional_number(row, "kv_transfer_bw_gbps"),
        kv_transfer_bytes_per_s=_optional_number(row, "kv_transfer_bytes_per_s"),
        max_concurrency=_optional_integer(row, "max_concurrency"), arrival_rps=_optional_number(row, "arrival_rps"),
        first_token_boundary=row.choice("first_token_boundary", boundary, "prefill_commit"),
        budget_s=_optional_number(row, "budget_s"), deadline_monotonic=deadline,
        pinned_parallel=row.optional("pinned_parallel", _pinned),
        pinned_prefill_parallel=row.optional("pinned_prefill_parallel", _pinned),
        pinned_decode_parallel=row.optional("pinned_decode_parallel", _pinned),
        raw_eager=row.flag("raw_eager"), optimizations=_solve_labels(row, "optimizations"),
        exclude_optimizations=_solve_labels(row, "exclude_optimizations"),
        compare_track=row.optional("compare_track", _nonempty_text), target_track=track, allow_unbound_formula=allow,
        primitive_table=Slot.of(primitives) if primitives is not None else EMPTY_SLOT,
        granted_workers=_optional_integer(row, "granted_workers"), jobs=row.optional("jobs", _solve_jobs),
        budget_controller=Slot.of(budget) if budget is not None else EMPTY_SLOT,
        efficiency_options=row.optional("efficiency_options", _efficiency_query),
        launch_runtime_binding=row.optional("launch_runtime_binding", wire_mapping),
    )


@dataclass(frozen=True, slots=True)
class ServiceMetrics:
    ttft_ms: Slot[float]
    tpot_ms: Slot[float]
    throughput_tokens_per_s: Slot[float]


def decode_service_metrics(document: CaseDocument, label: str) -> ServiceMetrics:
    row = WireFields(normalize_json_object(document, path=label), label)

    def metric(key: str) -> Slot[float]:
        result = _optional_number(row, key)
        if result.present and result.value < 0:
            raise ModelingError(f"negative_service_metric:{label}.{key}")
        return result

    return ServiceMetrics(metric("ttft_ms"), metric("tpot_ms"), metric("throughput_tokens_per_s"))


class _TraceStage(StrEnum):
    SPEC = "spec_field"
    POLICY = "policy_decision"
    LOGICAL = "logical_op"


def _normalize_trace_id(layer: CausalStage, raw_id: str) -> str:
    if layer == _TraceStage.SPEC.value:
        return raw_id.removeprefix("spec:")
    if layer == _TraceStage.LOGICAL.value:
        return raw_id.removeprefix("op:")
    return raw_id


def build_explain_map(compiled: FrontendCompiledStep) -> CausalExplainMap:
    """Materialize a detached 6-stage ``CausalExplainMap`` without touching IR provenance."""
    receipt = compiled.evaluated_origin.value if compiled.evaluated_origin.present else None
    total_step_ns = 0
    if receipt is not None:
        s = receipt.summary
        total_step_ns = (
            s.step_span_ns if s.step_span_ns > 0 else max(1, round(s.step_span_us * _NS_PER_US_INT))
        )
    builder = CausalExplainMapBuilder(total_step_ns=total_step_ns)
    trace = compiled.build_result.explain_trace

    node_key_map: dict[str, tuple[CausalStage, str]] = {}
    spec_nodes: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {}
    policy_nodes: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {}
    op_nodes: dict[str, str] = {}
    for node in trace.nodes:
        norm_id = _normalize_trace_id(node.layer, node.node_id)
        node_key_map[node.node_id] = (node.layer, norm_id)
        if node.layer == _TraceStage.SPEC.value:
            spec_nodes[norm_id] = (node.label, node.payload_pairs)
        elif node.layer == _TraceStage.POLICY.value:
            policy_nodes[norm_id] = (node.label, node.payload_pairs)
        else:
            op_nodes[norm_id] = node.label

    policy_specs: dict[str, list[str]] = defaultdict(list)
    op_policies: dict[str, list[str]] = defaultdict(list)
    op_specs: dict[str, list[str]] = defaultdict(list)
    for link in trace.links:
        if link.src_id not in node_key_map or link.dst_id not in node_key_map:
            raise ModelingError(f"unknown_explain_link:{link.src_id}:{link.dst_id}")
        src, dst = node_key_map[link.src_id], node_key_map[link.dst_id]
        if src[0] == _TraceStage.SPEC.value and dst[0] == _TraceStage.POLICY.value:
            policy_specs[dst[1]].append(src[1])
        elif src[0] == _TraceStage.POLICY.value and dst[0] == _TraceStage.LOGICAL.value:
            op_policies[dst[1]].append(src[1])
        elif src[0] == _TraceStage.SPEC.value and dst[0] == _TraceStage.LOGICAL.value:
            op_specs[dst[1]].append(src[1])

    for sid, (label, tags) in spec_nodes.items():
        builder.add_spec_field(sid, label=label, tags=tags)
    for pid, (label, tags) in policy_nodes.items():
        pid_specs = tuple(policy_specs[pid]) if pid in policy_specs else ()
        builder.add_policy_decision(pid, label=label, from_spec_fields=pid_specs, tags=tags)
    known_ops: set[str] = set()
    for oid, label in op_nodes.items():
        known_ops.add(oid)
        oid_policies = tuple(op_policies[oid]) if oid in op_policies else ()
        oid_specs = tuple(op_specs[oid]) if oid in op_specs else ()
        builder.add_logical_op(
            oid, label=label, from_decisions=oid_policies, from_spec_fields=oid_specs,
        )

    eval_by_occ: dict[OccurrenceKey, EvaluatedKernelReceipt] = (
        {kr.occurrence_key: kr for kr in receipt.kernels} if receipt is not None else {}
    )
    bn_events: dict[Bottleneck, list[str]] = defaultdict(list)
    bn_kernel_ns: dict[Bottleneck, int] = defaultdict(int)
    default_policy = ("policy:model_structure",) if "policy:model_structure" in policy_nodes else ()
    has_capture_policy = "policy:capture" in policy_nodes

    for _, rank_ops in compiled.physical_plan.kernels_by_rank:
        for op in rank_ops:
            occ = op.occurrence_key
            kid = f"r{occ[0]}:s{occ[1]}:i{occ[2]}:{occ[3]}"
            sym = op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id
            if receipt is not None and occ not in eval_by_occ:
                raise ModelingError(f"missing_evaluated_kernel:{occ}")
            kr = eval_by_occ[occ] if receipt is not None else None
            dur_ns = (
                (kr.duration_ns if kr.duration_ns > 0 else round(kr.duration_us * _NS_PER_US_INT))
                if kr is not None
                else 0
            )
            for src_op in op.source_logical_ids:
                if src_op not in known_ops:
                    known_ops.add(src_op)
                    builder.add_logical_op(src_op, label=src_op, from_decisions=default_policy)
            from_dec = ("policy:capture",) if (has_capture_policy and op.capture_mode != CaptureMode.EAGER.value) else ()
            builder.add_physical_kernel(
                kid, symbol=sym, duration_ns=dur_ns, stream_id=op.stream_id,
                label=f"{op.family}:{sym}", from_logical_ops=op.source_logical_ids, from_decisions=from_dec,
            )
            if kr is not None:
                ev_id = f"evt:{kid}"
                builder.add_engine_event(
                    ev_id, duration_ns=dur_ns, stream_id=kr.stream_id,
                    label=f"{kr.core_type}:{kr.bound_type}", from_kernels=(kid,),
                )
                bn = _BOUND_TYPE_TO_BOTTLENECK[kr.bound_type]
                bn_events[bn].append(ev_id)
                bn_kernel_ns[bn] += dur_ns

    if receipt is not None:
        seen_bns: set[Bottleneck] = set()
        for bn, ns in extract_bottlenecks_ns(receipt, total_step_ns):
            seen_bns.add(bn)
            ev_list = tuple(bn_events[bn]) if bn in bn_events else ()
            builder.add_bottleneck(bn.value, duration_ns=ns, label=bn.value, from_events=ev_list)
        for bn, ev_ids in bn_events.items():
            if bn not in seen_bns:
                builder.add_bottleneck(bn.value, duration_ns=bn_kernel_ns[bn], label=bn.value, from_events=ev_ids)
    return builder.build()


def _decode_geometry(request: DecodeRequest | VerifyRequest) -> tuple[int, int]:
    """Size the bound scenario for the widest query and longest active context."""
    width = request.verify_width if isinstance(request, VerifyRequest) else 1
    return width, max(resolve_or(request.context_lens, (request.context_len,)))


def _request_extent(row: RequestSpec) -> tuple[int, int]:
    return row.prompt_tokens + row.output_tokens, row.prompt_tokens


def _bind_case_request(case: Case, request: StepRequest) -> ResolvedStep:
    """Keep the declared sequence bounds and environment when resolving a dynamic request."""
    from mindie_agent.sim.hub.hardware_env import resolve_runtime_env_semantics
    from mindie_agent.sim.resolve.scenario import resolve_bound_scenario
    from mindie_agent.sim.spec.override_codec import parse_hccl_mode

    resolved = case_request_to_resolved_step(case, request)
    semantics = resolve_runtime_env_semantics(case.runtime, case.machine.arch_family)
    spec = resolved.scenario.spec
    if case.workload.requests:
        # The deployment needs one sequence for its capacity check. Keep the longest real
        # request together, while the resolved step retains all per-request views and ranks.
        longest = max(case.workload.requests, key=_request_extent)
        spec = spec.with_workload(
            prompt_tokens=longest.prompt_tokens, output_tokens=longest.output_tokens,
            prefix_tokens=longest.prefix_tokens, chunked_prefill=case.runtime.enable_chunked_prefill,
            async_scheduling=case.runtime.async_scheduling,
        )
    cann_version = case.runtime.environment_declaration.cann_version
    if cann_version:
        spec = spec.with_env(cann_version=cann_version)
    if semantics.hccl_op_expansion_origin == _ExpansionOrigin.ENV_EXPLICIT.value:
        spec = spec.with_env(hccl_op_expansion_mode=parse_hccl_mode(
            semantics.hccl_op_expansion_mode, "env.hccl_op_expansion_mode",
        ))
    if spec == resolved.scenario.spec:
        return resolved
    return resolve_step(
        resolve_bound_scenario(spec, case.model), resolved.request,
        state_version=request.state_version, placement=request.requests_by_replica,
    )


def resolve_profiler_step(case: Case, request: StepRequest) -> ResolvedStep:
    """Admit the original capture before resolving its device execution."""
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine

    reject_diagnostic_case(case)
    CanonicalOriginSpine(case).admit_step_request(request, frozenset())
    if not case.workload.requests:
        raise ValueError("profiler_step_requires_workload_requests")
    return _bind_case_request(case, request)


def case_and_request_to_resolved_step(
    case: Case,
    request: StepRequest | StepWorkloadRequest | None = None,
) -> ResolvedStep:
    """Bind the existing model once and retain request views, placement and step identity."""
    reject_diagnostic_case(case)
    bind = resolve_profiler_step if case.runtime.profiler_provenance.present else _bind_case_request
    if isinstance(request, StepRequest):
        return bind(case, request)
    if request is None:
        lengths = tuple(item.prompt_tokens for item in case.workload.requests)
        if not lengths:
            raise ValueError("case_step_requires_workload_or_explicit_request")
        request = DecodeRequest(bs=len(lengths), ctx=max(lengths), context_lens=lengths)
    phase: Phase
    match request:
        case PrefillRequest():
            phase = "prefill"
            tokens = max(resolve_or(request.prompt_lens, (request.prompt_len,))) - request.prefix_len
            context = request.prefix_len
        case DenoiseRequest():
            phase = "denoise_step"
            tokens, context = request.latent_tokens, 0
        case DecodeRequest() | VerifyRequest():
            phase = "decode"
            tokens, context = _decode_geometry(request)
    admission = case.runtime.admission.stage_e_admission_mode
    geometry = StepRequest(
        phase, tokens=tokens, context=context, sequences=request.bs, requests=request.request_views,
        scope="model", admission_mode=(
            SimulationAdmissionMode(admission) if admission else SimulationAdmissionMode.CERTIFIED_SHIPPING
        ),
    )
    bound = bind(case, geometry)
    # Preserve the caller's full dynamic contract (chunking, speculative acceptance, CFG, KV hits).
    return bound if bound.request == request else resolve_step(bound.scenario, request)
