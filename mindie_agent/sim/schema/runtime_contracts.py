# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Orthogonal strongly-typed runtime contracts for Sim backend execution.

[Role] Define ``Software``, ``Case``, scheduler capacity validation, and the
  diagnostic execution guard ``reject_diagnostic_case`` without legacy dict
  deserialization or ``dict <-> Case`` round-trip plumbing.
[Invariants] Runtime configuration contains typed execution mechanisms only.
  Diagnostic or unsealed declarations are rejected at execution boundaries.
[Timeouts & Locks] Pure in-memory validation; no I/O or locks.
[Side-Effect Policy] Strictly frozen immutable records.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType

from mindie_agent.contracts.stage_e_admission import ProvenanceTier
from mindie_agent.sim.ir.bindings import DEFAULT_HCCL_BUFFSIZE_MIB, CanonicalValueEncoder
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR, ResolvedMoeComm
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.json_wire import JsonTree

from . import runtime_features
from .common import ModelingError
from .dspark import DsparkSpec
from .hardware import Hardware
from .model import ModelSpec, SloSpec, WorkloadSpec
from .parallel import ParallelSpec
from .runtime_evidence import (
    PROVIDER_DECLARATION_FIELDS as PROVIDER_DECLARATION_FIELDS,
)
from .runtime_evidence import (
    CompilationDeclaration as CompilationDeclaration,
)
from .runtime_evidence import (
    CompilationScalar as CompilationScalar,
)
from .runtime_evidence import (
    FeatureTrackGapEntry as FeatureTrackGapEntry,
)
from .runtime_evidence import (
    FeatureTrackMechanismEntry as FeatureTrackMechanismEntry,
)
from .runtime_evidence import (
    FeatureTrackReportSpec as FeatureTrackReportSpec,
)
from .runtime_evidence import (
    ProfileReplicaAssignmentEntry as ProfileReplicaAssignmentEntry,
)
from .runtime_evidence import (
    ProfilerProvenance as ProfilerProvenance,
)
from .runtime_evidence import (
    ProfileStepEntry as ProfileStepEntry,
)
from .runtime_evidence import (
    ProfileStepGeometrySpec as ProfileStepGeometrySpec,
)
from .runtime_evidence import (
    ProfileStepSequenceEntry as ProfileStepSequenceEntry,
)
from .runtime_evidence import (
    ProviderPackageDeclaration as ProviderPackageDeclaration,
)
from .runtime_evidence import (
    RuntimeEnvironmentDeclaration as RuntimeEnvironmentDeclaration,
)
from .runtime_evidence import (
    ScopedTpOverride as ScopedTpOverride,
)
from .runtime_execution import (
    IndexCacheLayerGeometryEntry as IndexCacheLayerGeometryEntry,
)
from .runtime_execution import (
    IndexCachePageGeometrySpec as IndexCachePageGeometrySpec,
)
from .runtime_execution import (
    LayerIntEntry as LayerIntEntry,
)
from .runtime_execution import (
    LoraRuntimeSpec as LoraRuntimeSpec,
)
from .runtime_execution import (
    MediaGridSpec as MediaGridSpec,
)
from .runtime_execution import (
    OperatorSelectionNoteEntry as OperatorSelectionNoteEntry,
)
from .runtime_execution import (
    OperatorSelectionSummarySpec as OperatorSelectionSummarySpec,
)
from .runtime_execution import (
    PdPoolSummarySpec as PdPoolSummarySpec,
)
from .runtime_execution import (
    RankTokenOwnerPartition as RankTokenOwnerPartition,
)
from .runtime_execution import (
    RecipeBindingOriginEntry as RecipeBindingOriginEntry,
)
from .runtime_execution import (
    RequestMediaGridEntry as RequestMediaGridEntry,
)
from .runtime_execution import (
    RequestMediaTokensEntry as RequestMediaTokensEntry,
)
from .runtime_execution import (
    RuntimeExecutionOverrides as RuntimeExecutionOverrides,
)
from .runtime_execution import (
    RuntimeMediaEngramInput as RuntimeMediaEngramInput,
)
from .runtime_execution import (
    RuntimeOffloadSpec as RuntimeOffloadSpec,
)
from .runtime_execution import (
    RuntimeStartupMemoryProfile as RuntimeStartupMemoryProfile,
)
from .runtime_execution import (
    SparseKvOffloadBudgetSpec as SparseKvOffloadBudgetSpec,
)
from .runtime_execution import (
    VisionAccountingOverride as VisionAccountingOverride,
)
from .runtime_policies import (
    DsparkSlotOverrides as DsparkSlotOverrides,
)
from .runtime_policies import (
    QuantizedAllReduceOverride as QuantizedAllReduceOverride,
)
from .runtime_policies import (
    RuntimeAdmissionPolicy as RuntimeAdmissionPolicy,
)
from .runtime_policies import (
    RuntimeShardingOverrides as RuntimeShardingOverrides,
)
from .runtime_policies import (
    RuntimeSpeculativeAcceptanceSpec as RuntimeSpeculativeAcceptanceSpec,
)
from .runtime_policies import (
    RuntimeSpeculativeContractSpec as RuntimeSpeculativeContractSpec,
)
from .runtime_policies import (
    RuntimeSpeculativeInput as RuntimeSpeculativeInput,
)
from .runtime_policies import (
    RuntimeStackContext as RuntimeStackContext,
)
from .runtime_policies import (
    ShippingCollectivePolicy as ShippingCollectivePolicy,
)
from .runtime_policies import (
    SpeculativeAcceptanceSource as SpeculativeAcceptanceSource,
)
from .runtime_receipt import (
    AscendCompilationOptions as AscendCompilationOptions,
)
from .runtime_receipt import (
    ConfigPackageEvidenceEntry as ConfigPackageEvidenceEntry,
)
from .runtime_receipt import (
    DiffusionRequestedOptions as DiffusionRequestedOptions,
)
from .runtime_receipt import (
    KvTransferConfigOption as KvTransferConfigOption,
)
from .runtime_receipt import (
    PdKvTransferOptions as PdKvTransferOptions,
)
from .runtime_receipt import (
    SingleSpineContractReceipt as SingleSpineContractReceipt,
)
from .runtime_receipt import (
    SparseKvOffloadOptions as SparseKvOffloadOptions,
)
from .runtime_receipt import (
    SpineFieldOriginEntry as SpineFieldOriginEntry,
)
from .runtime_receipt import (
    SpineRequestedOptions as SpineRequestedOptions,
)
from .runtime_receipt import (
    StackExtraOptions as StackExtraOptions,
)

_CUDAGRAPH_MODES = {
    "NONE": ("none", (), False),
    "PIECEWISE": ("piecewise", (), True),
    "FULL": ("full", ("prefill", "decode"), False),
    "DECODE_ONLY_GRAPH_CAPTURE": ("full", ("decode",), False),
    "FULL_AND_PIECEWISE": ("piecewise", ("decode",), True),
}

RECORDED_SPEC_METHODS = ("eagle3", "dflash", "dflash2", "mtp")
REPORT_CACHE_DTYPES = ("auto", "bf16", "fp16", "fp8_e4m3", "int8")
_CACHE_DTYPE_ALIASES = {"c8": "int8", "fp8": "fp8_e4m3", "bfloat16": "bf16", "float16": "fp16"}


def _normalize_kv_cache_dtype(value: str) -> str:
    name = value.strip().lower()
    return _CACHE_DTYPE_ALIASES.get(name) or name


def _validate_speculative_acceptance(proposals: int, acceptance: float) -> float:
    if (
        proposals < 0 or isinstance(acceptance, bool) or not isinstance(acceptance, (int, float))
        or not isfinite(acceptance) or not 1 <= acceptance <= proposals + 1
    ):
        raise ModelingError("invalid_mtp_acceptance_length:expected_finite_value_in_[1,K+1]")
    return acceptance


def _flag(value: JsonValue, code: str) -> bool:
    if not isinstance(value, bool):
        raise ModelingError(code)
    return value


def _validate_software_record(result: Software) -> None:
    if not 0 < result.gpu_memory_utilization <= 1:
        raise ModelingError("memory_utilization_must_be_in_0_1")
    if min(
        result.max_num_batched_tokens, result.max_num_seqs, result.max_model_len,
        result.kv_block_size, result.pp_microbatches,
    ) < 1:
        raise ModelingError("scheduler_capacities_must_be_positive")
    if result.moe_recipe not in {"alltoall", "mc2", "tp_join_reduce",
                                 "local_expert_reduce"} or result.mc2_chunks < 1:
        raise ModelingError("moe_requires_registered_recipe_and_positive_mc2_chunks")
    if result.final_norm_scope not in {"all", "selected"}:
        raise ModelingError("final_norm_scope_requires_all_or_selected")
    if not isinstance(result.recover_ssm, bool):
        raise ModelingError("runtime_recover_ssm_invalid")
    runtime_features.validate_runtime_features(result)


_DEFAULT_KV_BLOCK_SIZE = 128
_DEFAULT_MTP_ACCEPTANCE: Slot[float] = Slot.of(1.0)
_EMPTY_JSON_MAPPING: Mapping[str, JsonValue] = MappingProxyType({})
_EMPTY_TREE_MAPPING: Mapping[str, JsonTree] = MappingProxyType({})
_DEFAULT_PARALLEL_SPEC = ParallelSpec()
_DEFAULT_RUNTIME_STACK_CONTEXT = RuntimeStackContext()
_DEFAULT_RUNTIME_ADMISSION = RuntimeAdmissionPolicy()
_DEFAULT_RUNTIME_SPECULATIVE = RuntimeSpeculativeInput()
_DEFAULT_RUNTIME_SHARDING = RuntimeShardingOverrides()
_DEFAULT_RUNTIME_EXECUTION = RuntimeExecutionOverrides()
_DEFAULT_RUNTIME_MEDIA_ENGRAM = RuntimeMediaEngramInput()
_DEFAULT_RUNTIME_ENVIRONMENT = RuntimeEnvironmentDeclaration(
    expansion_mode="",
    stack_expansion_mode="",
    task_queue_level=2,
    hccl_buffsize_mib=DEFAULT_HCCL_BUFFSIZE_MIB,
    hccl_buffsize_ep_mib=EMPTY_SLOT,
    hccl_intra_roce_enable=False,
    hccl_intra_pcie_enable=False,
    hccl_algorithms=EMPTY_SLOT,
    hccl_algo_overrides=(),
    allocator_settings="",
    cann_version="9.3",
    packages=ProviderPackageDeclaration(),
    configured_hccl_buffsize_mib=EMPTY_SLOT,
)



@dataclass(frozen=True, slots=True)
class _SoftwareFields:
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 256
    max_model_len: int = 32768
    max_num_input_tokens: Slot[int] = EMPTY_SLOT
    enable_chunked_prefill: bool = True
    kv_block_size: int = _DEFAULT_KV_BLOCK_SIZE
    kv_block_size_defaulted: bool = field(default=True, kw_only=True)
    gpu_memory_utilization: float = .9
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    pp_layer_partition: Slot[tuple[int, ...]] = EMPTY_SLOT
    pp_microbatches: int = 1
    async_scheduling: bool = False
    graph_mode: str = "auto"
    graph_capture_mode: str = "full"
    enable_torch_compile: bool = True
    enable_npugraph_ex: bool = True
    graph_buckets: tuple[int, ...] = ()
    graph_capture_keys: tuple[int, ...] = ()
    piecewise_capture_keys: tuple[int, ...] = ()
    decode_cudagraph_capture_request_sizes: tuple[int, ...] = ()
    mixed_mode: str = "none"
    splitting_ops: Slot[tuple[str, ...]] = EMPTY_SLOT
    invalid_full_modes: bool = False
    ep_alltoall_high_throughput: bool = False
    multistream_overlap_shared_expert: bool = False
    moe_recipe: str = "alltoall"
    mc2_chunks: int = 4
    mtp_acceptance_length: Slot[float] = Slot.of(1.0)
    acceptance_source: Slot[SpeculativeAcceptanceSource] = EMPTY_SLOT
    mtp_acceptance_by_output_tokens: tuple[tuple[int, float], ...] = ()
    recover_ssm: bool = False
    dspark: Slot[DsparkSpec] = EMPTY_SLOT
    engram_cpu_offload: bool = False
    stack_impl: str = ""
    stack_version: str = ""
    kernel_format: str = ""
    kernels: JsonObject = field(default_factory=dict)
    submission: Mapping[str, JsonTree] = field(default_factory=dict)
    serving_io: JsonObject = field(default_factory=dict)
    attention_policy: JsonObject = field(default_factory=dict)
    routing: JsonObject = field(default_factory=dict)
    tensor_layouts: JsonObject = field(default_factory=dict)
    final_norm_scope: str = "all"
    lowering_passes: tuple[str, ...] = ("activation_quantization",)
    memory: JsonObject = field(default_factory=dict)
    engine_feature_essence: Slot[EngineFeatureEssenceIR] = field(default=EMPTY_SLOT, repr=False, kw_only=True)
    resolved_moe_comm: Slot[ResolvedMoeComm] = field(default=EMPTY_SLOT, repr=False, kw_only=True)
    #: AllToAll/AllToAllV startup model: legacy, ring, log2, concurrent
    #: (direct/concurrent normalize here) or topology (declared by hardware).
    collective_startup_mode: str = "legacy"
    #: ``auto`` resolves eligible generic packed FP4 work on FP8 hardware.
    matrix_compute_policy: str = "auto"
    #: Shared prefix pools assert that equal keys denote equal immutable tokens.
    prefix_cache_mode: str = "private"
    #: Whether the semantic indexer reuses a physical prefix across queries.
    prefix_read_mode: str = "auto"
    #: Homogeneous cohort semantic-graph reuse: off, auto or require.
    homogeneous_graph_reuse: str = "off"
    environment: Slot[RuntimeEnvironmentDeclaration] = field(default=EMPTY_SLOT, kw_only=True)
    stack_context: RuntimeStackContext = field(default_factory=RuntimeStackContext, kw_only=True)
    admission: RuntimeAdmissionPolicy = field(default_factory=RuntimeAdmissionPolicy, kw_only=True)
    speculative_input: RuntimeSpeculativeInput = field(default_factory=RuntimeSpeculativeInput, kw_only=True)
    sharding_overrides: RuntimeShardingOverrides = field(default_factory=RuntimeShardingOverrides, kw_only=True)
    execution_overrides: RuntimeExecutionOverrides = field(default_factory=RuntimeExecutionOverrides, kw_only=True)
    media_engram: RuntimeMediaEngramInput = field(default_factory=RuntimeMediaEngramInput, kw_only=True)
    spine_contract: Slot[SingleSpineContractReceipt] = field(default=EMPTY_SLOT, kw_only=True)
    profiler_provenance: Slot[ProfilerProvenance] = field(default=EMPTY_SLOT, kw_only=True)


def _encode_dspark_slot(dspark: Slot[DsparkSpec], encode: CanonicalValueEncoder) -> JsonValue:
    if not dspark.present:
        return encode(EMPTY_SLOT)
    spec = dspark.value
    return encode(Slot.of({
        "draft_len": encode(spec.draft_len),
        "acceptance": encode(spec.acceptance),
        "acceptance_mode": encode(spec.acceptance_mode),
        "confidence": encode(spec.confidence),
        "confidence_threshold": encode(spec.confidence_threshold),
        "source": encode(spec.source),
        "label": encode(spec.label),
    }))


def _encode_moe_comm_slot(resolved_moe_comm: Slot[ResolvedMoeComm], encode: CanonicalValueEncoder) -> JsonValue:
    if not resolved_moe_comm.present:
        return encode(EMPTY_SLOT)
    comm = resolved_moe_comm.value
    return encode(Slot.of({
        "enable_fused_mc2": encode(comm.enable_fused_mc2),
        "mega_moe_supported": encode(comm.mega_moe_supported),
    }))


@dataclass(frozen=True, slots=True, init=False)
class Software(_SoftwareFields):
    def __init__(
        self,
        max_num_batched_tokens: int = 16384,
        max_num_seqs: int = 256,
        max_model_len: int = 32768,
        max_num_input_tokens: Slot[int] = EMPTY_SLOT,
        enable_chunked_prefill: bool = True,
        kv_block_size: int = _DEFAULT_KV_BLOCK_SIZE,
        gpu_memory_utilization: float = .9,
        parallel: ParallelSpec = _DEFAULT_PARALLEL_SPEC,
        pp_layer_partition: Slot[tuple[int, ...]] = EMPTY_SLOT,
        pp_microbatches: int = 1,
        async_scheduling: bool = False,
        graph_mode: str = "auto",
        graph_capture_mode: str = "full",
        enable_torch_compile: bool = True,
        enable_npugraph_ex: bool = True,
        graph_buckets: tuple[int, ...] = (),
        graph_capture_keys: tuple[int, ...] = (),
        piecewise_capture_keys: tuple[int, ...] = (),
        decode_cudagraph_capture_request_sizes: tuple[int, ...] = (),
        mixed_mode: str = "none",
        splitting_ops: Slot[tuple[str, ...]] = EMPTY_SLOT,
        invalid_full_modes: bool = False,
        ep_alltoall_high_throughput: bool = False,
        multistream_overlap_shared_expert: bool = False,
        moe_recipe: str = "alltoall",
        mc2_chunks: int = 4,
        mtp_acceptance_length: Slot[float] = _DEFAULT_MTP_ACCEPTANCE,
        acceptance_source: Slot[SpeculativeAcceptanceSource] = EMPTY_SLOT,
        mtp_acceptance_by_output_tokens: tuple[tuple[int, float], ...] = (),
        recover_ssm: bool = False,
        dspark: Slot[DsparkSpec] = EMPTY_SLOT,
        engram_cpu_offload: bool = False,
        stack_impl: str = "",
        stack_version: str = "",
        kernel_format: str = "",
        kernels: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        submission: Mapping[str, JsonTree] = _EMPTY_TREE_MAPPING,
        serving_io: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        attention_policy: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        routing: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        tensor_layouts: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        final_norm_scope: str = "all",
        lowering_passes: tuple[str, ...] = ("activation_quantization",),
        memory: Mapping[str, JsonValue] = _EMPTY_JSON_MAPPING,
        collective_startup_mode: str = "legacy",
        matrix_compute_policy: str = "auto",
        prefix_cache_mode: str = "private",
        prefix_read_mode: str = "auto",
        homogeneous_graph_reuse: str = "off",
        *,
        kv_block_size_defaulted: bool = True,
        engine_feature_essence: Slot[EngineFeatureEssenceIR] = EMPTY_SLOT,
        resolved_moe_comm: Slot[ResolvedMoeComm] = EMPTY_SLOT,
        environment: Slot[RuntimeEnvironmentDeclaration] = EMPTY_SLOT,
        stack_context: RuntimeStackContext = _DEFAULT_RUNTIME_STACK_CONTEXT,
        admission: RuntimeAdmissionPolicy = _DEFAULT_RUNTIME_ADMISSION,
        speculative_input: RuntimeSpeculativeInput = _DEFAULT_RUNTIME_SPECULATIVE,
        sharding_overrides: RuntimeShardingOverrides = _DEFAULT_RUNTIME_SHARDING,
        execution_overrides: RuntimeExecutionOverrides = _DEFAULT_RUNTIME_EXECUTION,
        media_engram: RuntimeMediaEngramInput = _DEFAULT_RUNTIME_MEDIA_ENGRAM,
        spine_contract: Slot[SingleSpineContractReceipt] = EMPTY_SLOT,
        profiler_provenance: Slot[ProfilerProvenance] = EMPTY_SLOT,
    ) -> None:
        _flag(enable_torch_compile, "runtime_feature_invalid:enable_torch_compile")
        _flag(enable_npugraph_ex, "runtime_feature_invalid:enable_npugraph_ex")
        _SoftwareFields.__init__(
            self,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            max_num_input_tokens=max_num_input_tokens,
            enable_chunked_prefill=enable_chunked_prefill,
            kv_block_size=kv_block_size,
            kv_block_size_defaulted=kv_block_size_defaulted,
            gpu_memory_utilization=gpu_memory_utilization,
            parallel=parallel,
            pp_layer_partition=pp_layer_partition,
            pp_microbatches=pp_microbatches,
            async_scheduling=async_scheduling,
            graph_mode=graph_mode,
            graph_capture_mode=graph_capture_mode,
            enable_torch_compile=enable_torch_compile,
            enable_npugraph_ex=enable_npugraph_ex,
            graph_buckets=graph_buckets,
            graph_capture_keys=graph_capture_keys,
            piecewise_capture_keys=piecewise_capture_keys,
            decode_cudagraph_capture_request_sizes=decode_cudagraph_capture_request_sizes,
            mixed_mode=mixed_mode,
            splitting_ops=splitting_ops,
            invalid_full_modes=invalid_full_modes,
            ep_alltoall_high_throughput=ep_alltoall_high_throughput,
            multistream_overlap_shared_expert=multistream_overlap_shared_expert,
            moe_recipe=moe_recipe,
            mc2_chunks=mc2_chunks,
            mtp_acceptance_length=mtp_acceptance_length,
            acceptance_source=acceptance_source,
            mtp_acceptance_by_output_tokens=mtp_acceptance_by_output_tokens,
            recover_ssm=recover_ssm,
            dspark=dspark,
            engram_cpu_offload=engram_cpu_offload,
            stack_impl=stack_impl,
            stack_version=stack_version,
            kernel_format=kernel_format,
            kernels={} if kernels is _EMPTY_JSON_MAPPING else dict(kernels),
            submission={} if submission is _EMPTY_TREE_MAPPING else submission,
            serving_io={} if serving_io is _EMPTY_JSON_MAPPING else dict(serving_io),
            attention_policy={} if attention_policy is _EMPTY_JSON_MAPPING else dict(attention_policy),
            routing={} if routing is _EMPTY_JSON_MAPPING else dict(routing),
            tensor_layouts={} if tensor_layouts is _EMPTY_JSON_MAPPING else dict(tensor_layouts),
            final_norm_scope=final_norm_scope,
            lowering_passes=lowering_passes,
            memory={} if memory is _EMPTY_JSON_MAPPING else dict(memory),
            engine_feature_essence=engine_feature_essence,
            resolved_moe_comm=resolved_moe_comm,
            collective_startup_mode=collective_startup_mode,
            matrix_compute_policy=matrix_compute_policy,
            prefix_cache_mode=prefix_cache_mode,
            prefix_read_mode=prefix_read_mode,
            homogeneous_graph_reuse=homogeneous_graph_reuse,
            environment=environment,
            stack_context=stack_context,
            admission=admission,
            speculative_input=speculative_input,
            sharding_overrides=sharding_overrides,
            execution_overrides=execution_overrides,
            media_engram=media_engram,
            spine_contract=spine_contract,
            profiler_provenance=profiler_provenance,
        )

    @property
    def kv_block_size_override(self) -> Slot[int]:
        if self.kv_block_size_defaulted and self.kv_block_size == _DEFAULT_KV_BLOCK_SIZE:
            return EMPTY_SLOT
        return Slot.of(self.kv_block_size)

    def mtp_acceptance_for_output(self, output_tokens: int) -> Slot[float]:
        for length, mean in reversed(self.mtp_acceptance_by_output_tokens):
            if length == output_tokens:
                return Slot.of(mean)
        return self.mtp_acceptance_length

    @property
    def environment_declaration(self) -> RuntimeEnvironmentDeclaration:
        """Resolve precedence across stack recommendations and caller launch inputs."""
        if self.environment.present:
            return self.environment.value
        return _DEFAULT_RUNTIME_ENVIRONMENT

    @property
    def model_runner_v2(self) -> bool:
        return self.stack_context.model_runner_v2.value_or(False)

    @property
    def npugraph_ex_enabled(self) -> bool:
        return self.enable_npugraph_ex and self.enable_torch_compile and (
            self.graph_capture_mode == "full" or self.captured_execution_mode == "FULL_AND_PIECEWISE"
        )

    @property
    def captured_execution_mode(self) -> str:
        """Return declared raw capture mode (preserving ``FULL_AND_PIECEWISE`` and ``DECODE_ONLY_GRAPH_CAPTURE``)."""
        return self.stack_context.captured_execution_mode

    @property
    def supports_full_decode_capture(self) -> bool:
        """True when decode steps may select full-graph capture (including ``FULL_AND_PIECEWISE``)."""
        return (
            not self.invalid_full_modes
            and (
                self.graph_capture_mode == "full"
                or self.captured_execution_mode == "FULL_AND_PIECEWISE"
            )
        )

    @property
    def supports_full_prefill_capture(self) -> bool:
        """True when prefill steps may select full-graph capture (excludes ``DECODE_ONLY_GRAPH_CAPTURE``)."""
        return (
            not self.invalid_full_modes
            and self.graph_capture_mode == "full"
            and "prefill" in _CUDAGRAPH_MODES[self.captured_execution_mode or "FULL"][1]
        )

    @property
    def supports_piecewise_capture(self) -> bool:
        """True when piecewise capture is eligible (``piecewise`` or ``FULL_AND_PIECEWISE``)."""
        return (
            self.graph_capture_mode == "piecewise"
            or self.captured_execution_mode == "FULL_AND_PIECEWISE"
        )

    def effective_capture_scope(self, phase: str, *, uniform: bool = True) -> str:
        """Resolve non-lossy capture scope for ``phase`` without collapsing ``FULL_AND_PIECEWISE``."""
        if self.graph_mode.lower() in {"none", "off", "eager", "disabled"} or self.ep_alltoall_high_throughput:
            return "none"
        norm_phase = str(phase or "").strip().lower()
        if norm_phase == "decode" and uniform and self.supports_full_decode_capture:
            return "full"
        if norm_phase == "prefill" and uniform and self.supports_full_prefill_capture:
            return "full"
        if self.supports_piecewise_capture and (
            norm_phase in {"decode", "prefill"}
            or self.mixed_mode not in {"none", "off"}
            or self.captured_execution_mode == "FULL_AND_PIECEWISE"
        ):
            return "piecewise"
        return "none"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "max_num_batched_tokens": encode(self.max_num_batched_tokens),
            "max_num_seqs": encode(self.max_num_seqs),
            "max_model_len": encode(self.max_model_len),
            "max_num_input_tokens": encode(self.max_num_input_tokens),
            "enable_chunked_prefill": encode(self.enable_chunked_prefill),
            "kv_block_size": encode(self.kv_block_size),
            "kv_block_size_defaulted": encode(self.kv_block_size_defaulted),
            "gpu_memory_utilization": encode(self.gpu_memory_utilization),
            "parallel": encode(self.parallel),
            "pp_layer_partition": encode(self.pp_layer_partition),
            "pp_microbatches": encode(self.pp_microbatches),
            "async_scheduling": encode(self.async_scheduling),
            "graph_mode": encode(self.graph_mode),
            "graph_capture_mode": encode(self.graph_capture_mode),
            "enable_torch_compile": encode(self.enable_torch_compile),
            "enable_npugraph_ex": encode(self.enable_npugraph_ex),
            "graph_buckets": encode(self.graph_buckets),
            "graph_capture_keys": encode(self.graph_capture_keys),
            "piecewise_capture_keys": encode(self.piecewise_capture_keys),
            "decode_cudagraph_capture_request_sizes": encode(self.decode_cudagraph_capture_request_sizes),
            "mixed_mode": encode(self.mixed_mode),
            "splitting_ops": encode(self.splitting_ops),
            "invalid_full_modes": encode(self.invalid_full_modes),
            "ep_alltoall_high_throughput": encode(self.ep_alltoall_high_throughput),
            "multistream_overlap_shared_expert": encode(self.multistream_overlap_shared_expert),
            "moe_recipe": encode(self.moe_recipe),
            "mc2_chunks": encode(self.mc2_chunks),
            "mtp_acceptance_length": encode(self.mtp_acceptance_length),
            "acceptance_source": encode(self.acceptance_source),
            "mtp_acceptance_by_output_tokens": encode(self.mtp_acceptance_by_output_tokens),
            "recover_ssm": encode(self.recover_ssm),
            "dspark": _encode_dspark_slot(self.dspark, encode),
            "engram_cpu_offload": encode(self.engram_cpu_offload),
            "stack_impl": encode(self.stack_impl),
            "stack_version": encode(self.stack_version),
            "kernel_format": encode(self.kernel_format),
            "kernels": encode(self.kernels),
            "submission": encode(self.submission),
            "serving_io": encode(self.serving_io),
            "attention_policy": encode(self.attention_policy),
            "routing": encode(self.routing),
            "tensor_layouts": encode(self.tensor_layouts),
            "final_norm_scope": encode(self.final_norm_scope),
            "lowering_passes": encode(self.lowering_passes),
            "memory": encode(self.memory),
            "engine_feature_essence": encode(self.engine_feature_essence),
            "resolved_moe_comm": _encode_moe_comm_slot(self.resolved_moe_comm, encode),
            "collective_startup_mode": encode(self.collective_startup_mode),
            "matrix_compute_policy": encode(self.matrix_compute_policy),
            "prefix_cache_mode": encode(self.prefix_cache_mode),
            "prefix_read_mode": encode(self.prefix_read_mode),
            "homogeneous_graph_reuse": encode(self.homogeneous_graph_reuse),
            "environment": encode(self.environment),
            "stack_context": encode(self.stack_context),
            "admission": encode(self.admission),
            "speculative_input": encode(self.speculative_input),
            "sharding_overrides": encode(self.sharding_overrides),
            "execution_overrides": encode(self.execution_overrides),
            "media_engram": encode(self.media_engram),
            "spine_contract": encode(self.spine_contract),
            "profiler_provenance": encode(self.profiler_provenance),
        }


_DEFAULT_SOFTWARE = Software()


@dataclass(frozen=True, slots=True)
class Case:
    machine: Hardware
    model: ModelSpec
    workload: WorkloadSpec
    runtime: Software = field(default_factory=Software)
    slo: SloSpec = field(default_factory=SloSpec)


def reject_diagnostic_case(case: Case) -> None:
    """Reject diagnostic runtime declarations at execution boundaries."""
    admission = case.runtime.admission
    diagnostic_value = ProvenanceTier.DIAGNOSTIC_UNSEALED.value
    if (admission.provenance_tier == diagnostic_value
            or admission.stage_e_admission_mode == diagnostic_value
            or admission.production_prediction is False
            or admission.diagnostic_mode is True):
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
