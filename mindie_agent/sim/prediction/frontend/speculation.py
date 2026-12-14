# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Draft generation across all 4 speculative archetypes (DSpark, V2 MTP, EAGLE3, NGram).

[Role] Derive proposal and context-initialization operator graphs from declared
  draft structures: Archetype 1 (DSpark/DFlash context-only prepare + single
  query block + serial replicated Markov chain), Archetype 2 (Ascend V2 MTP
  single-module / cyclic_nextn / multi_module_mtp), Archetype 3 (EAGLE / EAGLE3
  with replicated fc and d2t handling), and Archetype 4 (NGram zero-neural).
[Invariants] Proposals are verified before post-accept commitment and next-step
  drafting. DSpark context preparation executes zero routed FFN and zero
  attention scores. Replicated Markov chains emit zero vocab collectives.
[Timeouts & Locks] Bounded by scheduled proposal count and draft layers. No I/O.
[Side-Effect Policy] Constructs immutable operator records only.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypeGuard, overload, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.catalog import draft_spec as _draft_spec_mod
from mindie_agent.sim.catalog import implementation_evidence as evidence
from mindie_agent.sim.catalog.draft import FLOAT_WEIGHT_FORMATS, draft_quant, optional_draft_spec
from mindie_agent.sim.catalog.draft_geometry import (  # noqa: F401
    _draft_layer_plan,
    _reference_attention_plan,
    draft_layer_plans,
)
from mindie_agent.sim.catalog.draft_weights import draft_feature_projection_shard
from mindie_agent.sim.catalog.ops import compute_dtype_for
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.graph_rewriter import rewire_port_contract
from mindie_agent.sim.ir.leaf_specs import vector_cast
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    RequestTokenCount,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpPointwiseContract,
    OpSpeculationContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_semantics import VectorTermBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.body import _verify_query_len
from mindie_agent.sim.prediction.frontend.collective_builders import (
    standard_vocab_embedding_logical,
)
from mindie_agent.sim.prediction.frontend.context_parallel_builders import pcp_uniform_peer_rows
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_pcp_hidden_gather_restore_logical,
)
from mindie_agent.sim.prediction.frontend.draft_builders import (
    _ASCEND_PROLOG_ARCHS,
    _layer_owned_rows,
    emit_context_query_ready_logical,
    owned_scatter_rows,
)
from mindie_agent.sim.prediction.frontend.draft_builders import (
    draft_cache_requires_prolog_v3 as draft_cache_requires_prolog_v3,
)
from mindie_agent.sim.prediction.frontend.draft_builders import (
    draft_cache_requires_prolog_v3_scatter as draft_cache_requires_prolog_v3_scatter,
)
from mindie_agent.sim.prediction.frontend.draft_builders import (
    prepare_logical as prepare_draft_context_logical,
)
from mindie_agent.sim.prediction.frontend.draft_gqa_builders import (
    build_dspark_swa_indices_logical,
    uses_dspark_swa_indices,
)
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.frontend.native_norm_builders import rms_terms
from mindie_agent.sim.prediction.fusion_regions import (
    lookup_or,
    node_capture,
    node_primary_shape,
)
from mindie_agent.sim.prediction.implementation_selection import (
    SelectionRecord,
    resolve,
)
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.native_binding import (
    NativeField,
    freeze_native_fields,
    native_fields,
)
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import (
    DEFAULT_KV_LORA_RANK,
    DEFAULT_QK_ROPE_DIM,
    NATIVE_SUPPORTED_NOPE_DIMS,
    NATIVE_SUPPORTED_Q_LORA_RANKS,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.structure import stage_map
from mindie_agent.sim.prediction.transforms import insert_representations_logical
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import (
    AttentionExecutionHint,
    CacheRegionFormatSpec,
    LayerSequence,
)
from mindie_agent.sim.schema.speculative import (
    compute_speculative_accept_step as compute_speculative_accept_step,
)

if TYPE_CHECKING:
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model_types import DraftSpec, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.structure_native import WireFields, WireMap, WireValue
    from mindie_agent.sim.schema.workload import RequestView

    class _BodyFn(Protocol):
        def __call__(
            self, model: ModelSpec, runtime: Software, views: Sequence[RequestView], /, *,
            prefix: str, ready: str, tokens: int, mode: str, stages: Sequence[int],
            global_tokens: int, replica: int, machine: Hardware | None,
            topk_scope: dict[int, str] | None = ..., reuse_index_selection: bool = ...,
            hc_collapse_before_sp_gather: bool = ..., draft_attention_indices: str = ...,
        ) -> tuple[Sequence[LogicalOpNode], str]: ...

    class _LogitsFn(Protocol):
        def __call__(
            self, model: ModelSpec, runtime: Software, views: Sequence[RequestView],
            ready: str, /, *, prefix: str, mode: str, stage: int, sample: bool,
            input_tokens: int, normalized: bool = ..., selected_logit_rows: int,
            vocab_padding_size: int = ..., lmhead_pad_rows: int = ..., hc_collapsed: bool = ...,
        ) -> tuple[Sequence[LogicalOpNode], str]: ...

    class _FinalMixerFn(Protocol):
        def __call__(
            self, model: ModelSpec, ready: str, /, *, prefix: str, mode: str,
            stage: int, tokens: int, requests: tuple[str, ...],
        ) -> tuple[Sequence[LogicalOpNode], str]: ...

    class _SpeculationLogicalFrontend(Protocol):
        def partition_views(
            self, views: tuple[RequestView, ...], runtime: Software, padded: int, /, *,
            model: ModelSpec, lane: int | None,
        ) -> tuple[tuple[RequestView, ...], int, bool]: ...

        def pcp_cohort_tokens(
            self, views: Sequence[RequestView], local_views: Sequence[RequestView],
            local_tokens: int, runtime: Software, /, *, global_tokens: int,
            global_views: Sequence[RequestView],
        ) -> int | None: ...

        @property
        def body_logical(self) -> _BodyFn:
            ...

        @property
        def logits_logical(self) -> _LogitsFn:
            ...

        @property
        def final_mixer_logical(self) -> _FinalMixerFn:
            ...


@dataclass(frozen=True, slots=True)
class LogicalDraftRegion:
    """One pure SSA draft lowering region with its resolved software selections."""
    nodes: tuple[LogicalOpNode, ...]
    runtime: Software
    source_dtype: str
    local_tokens: int
    selection_fields: tuple[tuple[NativeField, ...], ...] = ()
    replay_scope: str | None = None

    @property
    def selections(self) -> tuple[SelectionRecord, ...]:
        return tuple(native_fields(fields) for fields in self.selection_fields)


_ImplementationSelections = tuple[SelectionRecord, ...]
_LogicalDraftProgramResult = tuple[list[LogicalDraftRegion], str | Sequence[str], tuple[int, str] | None]


class _DraftEnvironmentReplace(Protocol):
    @overload
    def __call__(
        self, runtime: Software, /, *, kernels: WireFields = ...,
        graph_capture_mode: str = ...,
    ) -> Software: ...

    @overload
    def __call__(self, parallel: ParallelSpec, /, *, cp: Slot[int], cp_plan: str) -> ParallelSpec: ...


# Native runtime declarations retain tuples, and ParallelSpec accepts a Slot
# in its constructor for a degree it stores as an int.
_replace_draft_environment: _DraftEnvironmentReplace = replace


@runtime_checkable
class _DraftQuantOverride(Protocol):
    @property
    def quant(self) -> QuantSpec | None: ...


class _CommMode(Protocol):
    def __str__(self) -> str: ...


@runtime_checkable
class _DraftCollapseOverride(Protocol):
    @property
    def hc_collapse_before_sp_gather(self) -> bool: ...


PROPOSAL_ID_BYTES = 8
_DRAFT_FP32_BYTES = 4
_DUAL_STREAM_FACTOR = 2
_DEFAULT_NORM_EPS = 1e-6
_LOGICAL_ROLE_BY_PHASE: Mapping[str, LogicalRole] = MappingProxyType({
    "prefill": "prefill", "decode": "decode", "mixed": "mixed", "denoise": "denoise",
    "text_encode": "text_encode", "vae_decode": "vae_decode", "vision_encode": "vision_encode",
    "draft": "draft", "draft_prefill": "draft", "verify": "verify",
})
_MESH_AXIS_BY_NAME: Mapping[str, MeshAxisName] = MappingProxyType({
    "world": "world", "external_dp": "external_dp", "dp": "dp", "pp": "pp", "cp": "cp",
    "pcp": "pcp", "dcp": "dcp", "tp": "tp", "ep": "ep", "local_tp": "local_tp",
    "expert_tp": "expert_tp", "expert_dp": "expert_dp", "replicated": "replicated",
    "custom_subgroup": "custom_subgroup",
})
_FUSED_EH_NORM_KERNEL = "_fused_eh_norm_kernel"
_FUSED_EH_NORM_CALLER = "torch.ops.vllm.glm5next_mtp_eh_norm"
_ADD_RMS_NORM_BIAS_KIND = "AddRmsNormBias"
_FUSED_EH_NORM_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    relative_path="vllm_ascend/ops/triton/linearnorm/fused_eh_norm.py",
    source_sha256="",
).to_declaration(_FUSED_EH_NORM_KERNEL)
_MTP_SP_CLOSE_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    relative_path="vllm_ascend/models/glm5next/model.py",
    source_sha256="",
).to_declaration("Glm5NextDecoderLayer.forward")
_MTP_SP_RESIDUAL_DEPS = 2
ORG_VOCAB_PADDING_SIZE = 64
QSA_INDEX_GROUP_TOKENS = 4
QSA_INDEX_COMPRESSED_GROUPS = 512
QSA_INDEX_RAW_TAIL_TOKENS = 3
QSA_INDEX_BUFFER_COLS = QSA_INDEX_COMPRESSED_GROUPS * QSA_INDEX_GROUP_TOKENS + QSA_INDEX_RAW_TAIL_TOKENS
KPOOL_TAIL_ALIGNMENT = 128
MLA_C8_SCALE_GROUP_SIZE = 128
_NON_NEURAL_SPEC_METHODS = frozenset({"ngram", "ngram_gpu"})
_DFLASH_SPEC_METHODS = frozenset({"dflash", "dflash2"})
_DSPARK_SPEC_METHODS = frozenset({"dspark", *_DFLASH_SPEC_METHODS})
PROLOG_ROLE = "mla_prolog"
FUSION_OPTION_ROLES = "roles"
FUSION_OPTION_PROFILES = ("program_profiles", "program_options")
_LOGGER = logging.getLogger(__name__)


def _ready_deps(ready: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(ready, str):
        return (ready,) if ready else ()
    return tuple(dict.fromkeys((str(dep) for dep in ready if str(dep)), True))


def _last_ready(ready: str | Sequence[str]) -> str:
    if isinstance(ready, str):
        return ready
    deps = _ready_deps(ready)
    return deps[-1] if deps else ""


def _logical_role(phase: str) -> LogicalRole:
    if phase in _LOGICAL_ROLE_BY_PHASE:
        return _LOGICAL_ROLE_BY_PHASE[phase]
    raise ModelingError(f"unsupported_speculation_phase:{phase!r}")


def _gather_mesh_axis(gather_node: LogicalOpNode) -> MeshAxisName:
    raw = (
        gather_node.sharding.group_axis.value.value
        if gather_node.sharding.group_axis.present
        else (
            gather_node.sharding.sequence_parallel.value.axis.value.value
            if gather_node.sharding.sequence_parallel.present
            and gather_node.sharding.sequence_parallel.value.axis.present
            else "tp"
        )
    )
    if raw in _MESH_AXIS_BY_NAME:
        return _MESH_AXIS_BY_NAME[raw]
    raise ModelingError(f"unsupported_sp_gather_mesh_axis:{raw!r}")


def _emit_draft_gemm_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    m: int, n: int, k: int, quant: QuantSpec, category: str, phase: str,
    family: Literal["gemm", "logits"] = "gemm",
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
) -> LogicalOpNode:
    m, n, k = int(m), int(n), int(k)
    if m < 0 or min(n, k) < 1:
        raise ModelingError(f"matrix_geometry_invalid:{op_id}:{m},{n},{k}")
    act_dt, w_dt, out_dt, comp_dt, q_contract, mm_exec = resolve_quant_matmul_contracts_logical(quant, category, m, n, k)
    merged_exec = replace(
        execution,
        lowering=replace(
            execution.lowering, semantic_family=Slot.of(OpFamilyId(family)),
            matrix_groups=mm_exec.lowering.matrix_groups, program_kind=mm_exec.lowering.program_kind,
        ),
        matrix=mm_exec.matrix,
    )
    ssa = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    ssa.matmul(
        ssa.input("x", (m, k), act_dt), weight_shape=(n, k), transpose_b=True,
        output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt), compute_dtype=Slot.of(comp_dt),
        accum_dtype=q_contract.accum_dtype.value_or(DTypeCode.FP32), name=op_id,
    )
    (node,) = ssa.emit_logical_nodes()
    return replace(node, semantic_kind=family, data_deps=deps, quant=q_contract, sharding=sharding, execution=merged_exec)


def _emit_draft_vector_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    shape: tuple[int, ...], dtype: str, family: str, phase: str,
    src_shape: tuple[int, ...] | None = None, input_dtype: str | None = None,
    control_deps: tuple[str, ...] = (), output_ports: tuple[TensorGeometry, ...] = (),
    extra_outputs: tuple[TensorGeometry, ...] = (), ports: OpPortContract | None = None,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
) -> LogicalOpNode:
    out_dt, in_dt = parse_dtype_code(dtype), parse_dtype_code(input_dtype or dtype)
    in_dims = shape if src_shape is None else src_shape
    ssa = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    x_in = ssa.input("x", in_dims, in_dt)
    if family == "cache_store":
        out_val = ssa.cache_store(x_in, kind="cache_store", output_dtype=Slot.of(out_dt), name=op_id)
    else:
        declared_outputs = (
            output_ports if output_ports
            else (TensorGeometry(PortName("norm" if family == "rmsnorm" else "output"), Slot.of(out_dt), Slot.of(shape)),)
            if in_dims != shape or family == "rmsnorm" else ()
        )
        (out_val, *_) = ssa.native_vector(
            ((PortName("x"), x_in),), family=OpFamilyId(family), output_dtype=Slot.of(out_dt),
            native_call=Slot.of(NativeCallDeclaration(outputs=declared_outputs)) if declared_outputs else EMPTY_SLOT,
            extra_outputs=extra_outputs, name=op_id,
        )
    for dep in control_deps:
        ssa.add_control_dep(out_val, NodeId(dep))
    (node,) = ssa.emit_logical_nodes()
    fmt = Slot.of(op_enums.parse_numeric_format(dtype))
    eff_ports = (
        ports if ports is not None
        else OpPortContract(control_edges=node.ports.control_edges) if control_deps
        else EMPTY_OP_PORT_CONTRACT
    )
    return replace(
        node, data_deps=deps, ports=eff_ports, quant=OpQuantContract(input_format=fmt, output_format=fmt),
        sharding=sharding,
        execution=replace(execution, lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family)))),
    )


def _emit_draft_comm_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    family: Literal["pp_p2p", "allgather", "allreduce"], axis: MeshAxisName, shape: tuple[int, ...],
    dtype: str, phase: str, group_size: int = 1, dim: int = 0, src_shape: tuple[int, ...] | None = None,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT, component_exit: bool = False,
) -> LogicalOpNode:
    dt = parse_dtype_code(dtype)
    ssa = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    in_dims = shape if src_shape is None else src_shape
    x_in = ssa.input("x", in_dims, dt)
    if family == "allreduce" or (family == "allgather" and in_dims[dim] * group_size == shape[dim]):
        out_val = ssa.collective(x_in, kind=family, axis=axis, group_size=group_size, dim=dim, name=op_id)
    else:
        (out_val,) = ssa.native_vector(
            ((PortName("x"), x_in),), family=OpFamilyId(family), output_dtype=Slot.of(dt),
            native_call=Slot.of(NativeCallDeclaration(outputs=(
                TensorGeometry(PortName("output"), Slot.of(dt), Slot.of(shape)),
            ))),
            name=op_id,
        )
    if component_exit:
        ssa.mark_component_exit(out_val)
    (node,) = ssa.emit_logical_nodes()
    comm_sharding = replace(
        sharding,
        group_axis=sharding.group_axis if sharding.group_axis.present else Slot.of(AxisName(axis)),
        comm_axis=sharding.comm_axis if sharding.comm_axis.present else Slot.of(AxisName(axis)),
        collective=node.sharding.collective if node.sharding.collective.present else sharding.collective,
        comm_group_size=(
            sharding.comm_group_size if sharding.comm_group_size.present
            else Slot.of(group_size) if group_size > 1 else EMPTY_SLOT
        ),
    )
    ports = OpPortContract(component_exit=Slot.of(True)) if component_exit else EMPTY_OP_PORT_CONTRACT
    return replace(
        node, data_deps=deps, quant_role="collective", is_component_exit=component_exit,
        ports=ports, sharding=comm_sharding, execution=EMPTY_OP_EXECUTION_CONTRACT,
    )


def _explicit_spec_method(runtime: Software) -> str:
    if runtime.engine_feature_essence.present:
        spec = runtime.engine_feature_essence.value.speculative
        if spec.draft_mode == "none":
            return "none"
        if spec.method != "none":
            return spec.method
    return runtime.speculative_input.spec_method.strip().lower()


def _declared_draft_mode(runtime: Software) -> Slot[str]:
    if runtime.engine_feature_essence.present:
        draft_mode = runtime.engine_feature_essence.value.speculative.draft_mode
        if draft_mode:
            return Slot.of(draft_mode)
    mode = runtime.speculative_input.draft_mode
    return Slot.of(mode) if mode else EMPTY_SLOT


def _spec_method(runtime: Software) -> str:
    explicit = _explicit_spec_method(runtime)
    if explicit:
        return explicit
    return _declared_draft_mode(runtime).value_or("").strip().lower()


def _configured_draft_proposal_tokens(runtime: Software) -> int:
    if runtime.engine_feature_essence.present:
        spec = runtime.engine_feature_essence.value.speculative
        if spec.draft_mode == "none":
            return 0
        if spec.num_speculative_tokens > 0:
            return spec.num_speculative_tokens
    spec_in = runtime.speculative_input
    if spec_in.draft_proposal_tokens_declared:
        prop = spec_in.draft_proposal_tokens
        return prop if isinstance(prop, int) else max(prop, default=0)
    if spec_in.num_speculative_tokens_declared:
        return spec_in.num_speculative_tokens
    return 0


def _effective_draft_context_cap(draft: DraftSpec, runtime: Software) -> int:
    candidates = (draft.max_position_embeddings, runtime.speculative_input.draft_max_model_len)
    return min((candidate for candidate in candidates if candidate > 0), default=0)


def tag_draft_nodes_logical(
    nodes: Sequence[LogicalOpNode], rows_by_request: Mapping[str, int], *,
    step: int = 0, module_index: Slot[int] = EMPTY_SLOT,
) -> tuple[LogicalOpNode, ...]:
    """Attach the actual draft producer identity and materialized row counts on SSA nodes."""
    rows = tuple(RequestTokenCount(request, count) for request, count in sorted(rows_by_request.items()))
    result: list[LogicalOpNode] = []
    for node in nodes:
        capture = replace(node_capture(node), producer_scope="draft", draft_step=Slot.of(step), spec_module_idx=module_index)
        work = node.execution.token_work
        if not work.selected_tokens_by_request:
            work = replace(work, selected_tokens_by_request=rows)
        result.append(replace(
            node, speculative_role=Slot.of("draft_step"), capture=Slot.of(capture),
            execution=replace(node.execution, token_work=work),
        ))
    return tuple(result)


def _draft_enforce_eager(runtime: Software) -> bool:
    if runtime.speculative_input.draft_enforce_eager.value_or(False):
        return True
    if runtime.spine_contract.present:
        req = runtime.spine_contract.value.requested_options
        if req.draft_enforce_eager.value_or(False) or req.enforce_eager_draft.value_or(False):
            return True
    return False


def _is_binding_dict(value: WireValue | None) -> TypeGuard[WireMap]:
    return isinstance(value, dict)


def _target_prolog_has_custom_cache_layout(binding: WireValue | None) -> bool:
    if not _is_binding_dict(binding):
        return False
    opts = binding.get("options")
    return _is_binding_dict(opts) and bool(opts.get("cache_layout"))


def _validate_draft_mla_prolog(plan: LayerPlan, model: ModelSpec, runtime: Software) -> None:
    """Check the inherited V3/V4 projection ABI for an unpacked draft layer."""
    quant = model.quant.value
    categories = ("mla.q_a", "mla.q_b", "mla.kv_a")
    weights = {quant.format_for(category) for category in categories}
    activations = {compute_dtype_for(quant, category)[1] for category in categories}
    if len(weights) != 1 or len(activations) != 1:
        raise ModelingError("mla_prolog_v3_projection_port_precision_mismatch")
    proj_w, proj_act = next(iter(weights)), next(iter(activations))
    arch = runtime.stack_context.target_arch.strip().upper()
    if arch:
        if arch not in _ASCEND_PROLOG_ARCHS:
            raise ModelingError(f"mla_prolog_v3_arch_unsupported:{arch}")
        if arch in {"A2", "A3"}:
            if "fp8_e4m3" in {proj_w, proj_act}:
                raise ModelingError("mla_prolog_v4_mxfp8_requires_a5")
            if quant.kv_dtype.strip().lower().startswith("fp8"):
                raise ModelingError("mla_prolog_v3_fp8_kv_requires_a5")
    if (plan.mla_variant != "latent_mla" or plan.cache_kind != "dense"
            or plan.kv_lora_rank != DEFAULT_KV_LORA_RANK
            or plan.qk_nope_head_dim not in NATIVE_SUPPORTED_NOPE_DIMS
            or plan.qk_rope_head_dim != DEFAULT_QK_ROPE_DIM
            or runtime.parallel.cp < 1 or runtime.parallel.pcp < 1
            or model.activation_dtype != "bf16"
            or quant.kv_dtype not in {"bf16", "fp8_e4m3"}
            or proj_w not in {"bf16", "int8", "fp8_e4m3"}):
        raise ModelingError("mla_prolog_v3_declared_operand_domain_unsupported")
    if plan.q_lora_rank and plan.q_lora_rank not in NATIVE_SUPPORTED_Q_LORA_RANKS:
        raise ModelingError("mla_prolog_v3_query_lora_rank_unsupported")
    if proj_act == model.activation_dtype:
        return
    if "activation_quantization" not in runtime.lowering_passes:
        raise ModelingError("mla_prolog_v3_quantized_operands_require_activation_quantization")
    declared = dict(quant.category_overrides).keys() | set(quant.exclusions)
    idx_q_cat = "indexer_fp8" if "indexer.wq" not in declared and "indexer_fp8" in declared else "indexer.wq"
    if ((plan.indexer or plan.owns_topk or plan.index_query_per_layer)
            and compute_dtype_for(quant, idx_q_cat)[1] != proj_act):
        raise ModelingError("mla_prolog_v3_query_norm_indexer_activation_mismatch")


def _draft_mla_prolog_eligible(draft_model: ModelSpec | None, runtime: Software) -> bool:
    """True iff every draft MLA layer satisfies ascend_mla_prolog_v3 validation."""
    if draft_model is None:
        return False
    mla_plans = [
        p for p in draft_model.layer_plans
        if p.attention == "mla"
        and str(p.mla_variant or "latent_mla") == "latent_mla"
    ]
    if not mla_plans:
        return False
    for plan in mla_plans:
        try:
            _validate_draft_mla_prolog(plan, draft_model, runtime)
        except ModelingError as exc:
            _LOGGER.warning("Inherited MLA prolog is incompatible with draft layer %s: %s",
                            plan.index, exc)
            return False
    return True


def _copy_binding_fields(value: WireValue | None) -> WireFields:
    if not value:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, Sequence):
        raise TypeError(f"'{type(value).__name__}' object is not iterable")
    fields: WireFields = {}
    for index, pair in enumerate(value):
        if not isinstance(pair, (Sequence, Mapping)):
            raise TypeError(f"cannot convert dictionary update sequence element #{index} to a sequence")
        if len(pair) != 2:
            raise ValueError(f"dictionary update sequence element #{index} has length {len(pair)}; 2 is required")
        key, item = pair
        if not isinstance(key, str):
            raise TypeError(f"invalid binding field name: {key!r}")
        fields[key] = item
    return fields


def _independent_draft_runtime(
    runtime: Software,
    selections: _ImplementationSelections = (),
    *,
    draft_model: ModelSpec | None = None,
) -> Software:
    """Use the independent draft's declared writer for its body prolog."""
    kernels: WireFields = dict(runtime.kernels or ())
    lowerings = _copy_binding_fields(kernels.get("lowerings"))
    eager_draft = _draft_enforce_eager(runtime)
    if eager_draft:
        lowerings.pop(PROLOG_ROLE, None)
        lowerings.pop("native_fusion", None)
        return _replace_draft_environment(
            runtime,
            graph_capture_mode="none",
            kernels={**kernels, "lowerings": lowerings},
        )
    if draft_model is not None and isinstance(lowerings.get("paged_mla_attention"), str):
        draft_kv_dtype = draft_model.kv_dtype.strip().lower()
        dtype_bytes(draft_kv_dtype)
        if draft_kv_dtype not in {"bf16", "bfloat16"}:
            lowerings.pop("paged_mla_attention")
            kernels["lowerings"] = lowerings
            runtime = _replace_draft_environment(runtime, kernels=kernels)
    if PROLOG_ROLE not in lowerings:
        return runtime
    draft_binding = any(choice["selector"] == PROLOG_ROLE for choice in selections)
    prolog_decl = lowerings.get(PROLOG_ROLE)
    compatible_plain_prolog = (
        not draft_binding
        and not _target_prolog_has_custom_cache_layout(prolog_decl)
        and (isinstance(prolog_decl, str) or (
            isinstance(prolog_decl, dict) and "cases" not in prolog_decl
        ))
        and _draft_mla_prolog_eligible(draft_model, runtime)
    )
    if not draft_binding and not compatible_plain_prolog:
        lowerings.pop(PROLOG_ROLE)
        return _replace_draft_environment(runtime, kernels={**kernels, "lowerings": lowerings})
    if compatible_plain_prolog:
        lowerings[PROLOG_ROLE] = "ascend_mla_prolog_v3"
    fusion = lowerings.get("native_fusion")
    if _is_binding_dict(fusion):
        options = _copy_binding_fields(fusion.get("options"))
        options[FUSION_OPTION_ROLES] = (PROLOG_ROLE,)
        for key in FUSION_OPTION_PROFILES:
            value = options.get(key)
            if _is_binding_dict(value):
                options[key] = {name: item for name, item in value.items()
                                if name == PROLOG_ROLE}
        traffic = options.get("traffic_profile")
        if _is_binding_dict(traffic):
            options["traffic_profile"] = {
                name: item for name, item in traffic.items() if name == PROLOG_ROLE}
        lowerings["native_fusion"] = {**fusion, "options": options}
    kernels["lowerings"] = lowerings
    return _replace_draft_environment(runtime, kernels=kernels)


def _cyclic_draft_model(model: ModelSpec, plans: Sequence[LayerPlan], step: int) -> ModelSpec:
    """One declared NextN block for the proposal step it owns."""
    plan = plans[step % len(plans)]
    return replace(model, layers=1, layer_plans=LayerSequence.from_layers((plan,)))


def _resolve_draft_c8_arch(runtime: Software | None, machine: Hardware | None) -> str:
    if machine is not None:
        m_arch = str(machine.arch_family or "").strip().lower()
        if m_arch:
            return m_arch if m_arch in {"a2", "a3", "a5"} else ""
    raw_arch = runtime.stack_context.target_arch.strip().lower() if runtime is not None else ""
    if raw_arch in {"a2", "a3", "a5"}:
        return raw_arch
    return ""


def _draft_cache_model(
    model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec,
    runtime: Software | None, machine: Hardware | None,
) -> tuple[ModelSpec, bool]:
    draft_kv_dtype = draft_model.quant.value.kv_dtype
    dtype_bytes(draft_kv_dtype)
    c8_mla_active = (
        draft.attention_kind == "mla" and draft.kind in {"dspark", "mtp_dspark"}
        and not draft.kv_dtype and not is_raw_eager(runtime)
        and (not isinstance(draft, _DraftQuantOverride) or draft.quant is None)
        and bool(runtime is not None and runtime.speculative_input.latent_moe_dspark_c8_mla)
    )
    if draft.attention_kind == "mla":
        arch = _resolve_draft_c8_arch(runtime, machine)
        if c8_mla_active and arch == "a5":
            draft_kv_dtype = "fp8_e4m3"
            draft_model = replace(draft_model, quant=Slot.of(replace(draft_model.quant.value, kv_dtype="fp8_e4m3")))
            cache_reps: tuple[CacheRegionFormatSpec, ...] = (
                CacheRegionFormatSpec(region_key="mla_kv", dtype="fp8_e4m3"),
            )
        elif c8_mla_active and arch == "a3":
            draft_kv_dtype = "int8"
            draft_model = replace(draft_model, quant=Slot.of(replace(draft_model.quant.value, kv_dtype="int8")))
            rope_elems = int(draft.qk_rope_head_dim or 0)
            cache_reps = (
                CacheRegionFormatSpec(
                    region_key="mla_kv", dtype="int8", group_size=MLA_C8_SCALE_GROUP_SIZE,
                    scale_dtype="fp32", suffix_elements=rope_elems,
                    suffix_dtype="bf16" if rope_elems > 0 else "",
                ),
            )
        else:
            cache_reps = (CacheRegionFormatSpec(region_key="mla_kv", dtype=draft_kv_dtype),)
        context_prolog_v3 = draft_cache_requires_prolog_v3(model, runtime=runtime, machine=machine)
    else:
        context_prolog_v3 = False
        cache_reps = (
            CacheRegionFormatSpec(region_key="gqa_kv", dtype=draft_kv_dtype),
            CacheRegionFormatSpec(region_key="kv_cache", dtype=draft_kv_dtype),
        )
    attn_exec = (
        replace(draft_model.cache_policy.attention_execution.value, dcp_indexer_sharded=False)
        if draft_model.cache_policy.attention_execution.present
        else AttentionExecutionHint(dcp_indexer_sharded=False)
    )
    policy = replace(
        draft_model.cache_policy,
        cache_allocator="",
        cache_representations=cache_reps,
        attention_execution=Slot.of(attn_exec),
    )
    return replace(draft_model, kv_dtype=draft_kv_dtype, cache_policy=policy), context_prolog_v3


def resolve_ar_draft_capture_mode(
    runtime: Software, draft: DraftSpec | None, *, step: int, decode_query_len: int,
    decode_request_sizes: Sequence[int] | None = None,
    moe_comm_selector: Callable[[int], _CommMode] | None = None,
) -> tuple[str, tuple[int, ...]]:
    """Enforce VA target_dependent_ar/aclgraph.py:50-106 PCP downgrade & width-1 MoE ALLTOALL filter."""
    from ..graph import GraphPolicy

    raw_mode = GraphPolicy.decode_mode(runtime)
    if _draft_enforce_eager(runtime):
        return "none", ()
    mode, pcp = raw_mode, int(runtime.parallel.pcp or 1)
    if pcp > 1 and int(decode_query_len) > 1 and mode in {"full", "full_and_piecewise"}:
        mode = "piecewise" if mode == "full_and_piecewise" else "none"
    sizes = tuple(int(s) for s in (decode_request_sizes or ()))
    if (sizes and int(decode_query_len) == 1 and draft is not None
            and int(draft.num_experts or 0) > 0 and mode in {"full", "full_and_piecewise"}):
        def _comm_of(sz: int) -> str:
            if callable(moe_comm_selector):
                return str(moe_comm_selector(sz)).strip().lower()
            return (runtime.sharding_overrides.moe_comm_mode or runtime.moe_recipe or "").strip().lower()
        sizes = tuple(sz for sz in sizes if _comm_of(sz) != "alltoall")
    del step
    return mode, sizes


def _is_dspark_block_draft(draft: DraftSpec, spec_method: str) -> bool:
    return bool(
        spec_method in _DSPARK_SPEC_METHODS
        or draft.kind in {"dspark", "mtp_dspark", "dflash"}
        or draft.noncausal_query_block
        or draft.execution_mode == "block_dspark"
    )


def _validate_method_draft_compatibility(spec_method: str, draft: DraftSpec) -> None:
    """Reject contradictory explicit spec_method vs attached DraftSpec kind."""
    method = str(spec_method or "").strip().lower()
    if not _draft_spec_mod.draft_compatible_with_spec_method(draft, method):
        raise ModelingError(f"draft_structure_incompatible_for_speculative_method:{method}:{draft.kind}")


def _resolve_draft_tp(runtime: Software, draft: DraftSpec) -> int:
    """Resolve single draft TP consistent with target_tp; fail fast on contradictory overrides."""
    del draft
    target_tp = max(1, int(runtime.parallel.tp or 1))
    req_tp = runtime.speculative_input.speculative_draft_tensor_parallel_size
    if req_tp > 0:
        if req_tp != target_tp:
            raise ModelingError(
                f"draft_tp_mismatch_with_target_tp:draft_tp={req_tp}:target_tp={target_tp}"
            )
        return req_tp
    return target_tp


def _dspark_physical_kv_row_bytes(
    model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec, layer_idx: int,
    runtime: Software, *, kv_dtype: str,
) -> int:
    """Physical per-row bytes for one DSpark cache write, honoring packed pitch formats."""
    from mindie_agent.sim.catalog.cache_pools import _draft_row_bytes_int, _packed_mla_row_bytes
    if str(kv_dtype).strip().lower() in {"int8", "c8", "fp8", "fp8_e4m3", "mxfp8"} and layer_idx < len(draft_model.layer_plans):
        return int(_packed_mla_row_bytes(draft_model, draft_model.layer_plans[layer_idx]))
    return int(_draft_row_bytes_int(model, draft, tp=max(1, int(runtime.parallel.tp or 1))))


def _dspark_sample_from_anchor(draft: DraftSpec, runtime: Software, spec_method: str) -> bool:
    contract = runtime.speculative_input.speculative_contract
    if contract.present and contract.value.sample_from_anchor:
        if spec_method in _DFLASH_SPEC_METHODS:
            raise ModelingError("dflash_rejects_sample_from_anchor")
        return True
    if spec_method in _DFLASH_SPEC_METHODS:
        return False
    return draft.sample_from_anchor.value_or(draft.kind in {"dspark", "mtp_dspark"})


def _hc_collapse_before_sp_gather(draft: DraftSpec, runtime: Software) -> bool:
    contract = runtime.speculative_input.speculative_contract
    if contract.present and contract.value.hc_collapse_before_sp_gather:
        return True
    if isinstance(draft, _DraftCollapseOverride):
        return bool(draft.hc_collapse_before_sp_gather)
    return bool(
        int(draft.mhc_mult) > 1
        and int(draft.layers) > 1
        and str(draft.context_projection_mode) == "shared_compressed_kv"
    )


def _draft_sp_enabled(runtime: Software, draft: DraftSpec, *, is_dspark: bool) -> bool:
    if not is_dspark or int(runtime.parallel.tp or 1) <= 1:
        return False
    if (draft.attention_kind == "mla" and not draft.num_experts
            and not any(layer.ffn == "moe" for layer in draft.layer_plans)):
        return False
    if "sequence_parallel" in (runtime.kernels or {}):
        return True
    if runtime.engine_feature_essence.present and runtime.engine_feature_essence.value.sequence_parallel.enabled:
        return True
    return runtime.sharding_overrides.sp_enabled.value_or(False)


def _swa_body_views(draft: DraftSpec, views: tuple[RequestView, ...]) -> tuple[RequestView, ...]:
    if draft.architecture != "swa" or draft.sliding_window <= 0:
        return views
    from .draft_attention_geometry import _cap_draft_views

    return tuple(
        replace(view, padded_seq_len=min(view.padded_seq_len, draft.sliding_window))
        for view in _cap_draft_views(views, draft.sliding_window)
    )


def _draft_capture_bucket(runtime: Software, logical_rows: int) -> int:
    explicit = runtime.speculative_input.draft_capture_bucket.value_or(0)
    if explicit > 0:
        return explicit
    keys = tuple(int(k) for k in (runtime.graph_capture_keys or ()) if int(k) > 0)
    if not keys:
        return 0
    for key in sorted(keys):
        if key >= logical_rows:
            return key
    return 0


def _draft_gemm_quant(model: ModelSpec) -> QuantSpec:
    if model.quant.present:
        return model.quant.value
    # GEMM used to receive None for a missing draft quantization declaration.
    raise AttributeError("'NoneType' object has no attribute 'for_category'")


def build_draft_features_logical(
    model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec, step_model: ModelSpec, runtime: Software,
    *, previous: str | Sequence[str], prefix: str, stage: int, requests: tuple[str, ...],
    rows: int, feature_rows: int, tp: int, phase: str = "draft",
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit draft feature-projection and cross-stage transfer nodes as pure SSA ``LogicalOpNode``s."""
    nodes: list[LogicalOpNode] = []
    base_deps = _ready_deps(previous)
    feature_deps = list(base_deps)
    targets = stage_map(model, runtime)
    for layer_id in draft.target_layer_ids:
        if layer_id < len(targets) and targets[layer_id] != stage:
            transfer = _emit_draft_comm_logical(
                op_id=f"{prefix}features_from{layer_id}", deps=base_deps, stage=stage, layer=-1,
                requests=requests, family="pp_p2p", axis="pp", shape=(feature_rows, model.hidden_size),
                dtype=model.activation_dtype, phase=phase,
                sharding=OpShardingContract(
                    group_axis=Slot.of(AxisName("pp")), comm_axis=Slot.of(AxisName("pp")),
                    source_stage=Slot.of(targets[layer_id]), destination_stage=Slot.of(stage),
                ),
            )
            nodes.append(transfer)
            feature_deps.append(transfer.op_id)
    replicated_fc = draft_feature_projection_shard(draft) == "replicated"
    out_cols = step_model.hidden_size if replicated_fc else ((step_model.hidden_size + tp - 1) // tp)
    step_quant = _draft_gemm_quant(step_model)
    proj_id = prefix + "features"
    if feature_rows < 0 or min(out_cols, draft.input_width) < 1:
        raise ModelingError(f"matrix_geometry_invalid:{proj_id}:{feature_rows},{out_cols},{draft.input_width}")
    if rows and draft.input_mode == "dual_normalized":
        draft_q = _draft_gemm_quant(draft_model)
        projected: list[str] = []
        for component in ("embedding", "target_hidden"):
            norm_n = _emit_draft_vector_logical(
                op_id=f"{prefix}{component}_norm", deps=tuple(feature_deps), stage=stage, layer=-1,
                requests=requests, shape=(rows, draft.hidden_size), dtype=draft.activation_dtype,
                family="rmsnorm", phase=phase,
            )
            proj_n = _emit_draft_gemm_logical(
                op_id=f"{prefix}{component}_projection", deps=(norm_n.op_id,), stage=stage, layer=-1,
                requests=requests, m=rows, n=draft.hidden_size, k=draft.hidden_size,
                quant=draft_q, category="linear_param_bf16", phase=phase,
            )
            nodes.extend((norm_n, proj_n))
            projected.append(proj_n.op_id)
        add_n = _emit_draft_vector_logical(
            op_id=proj_id, deps=tuple(projected), stage=stage, layer=-1, requests=requests,
            shape=(rows, draft.hidden_size), dtype=draft.activation_dtype, family="add", phase=phase,
        )
        nodes.append(add_n)
        return tuple(nodes), add_n.op_id
    if rows:
        proj_deps = tuple(feature_deps)
        if draft.input_mode == "normalized_concat":
            (fused_eh,) = build_fused_eh_norm_logical(
                op_id=prefix + "eh_norm", deps=proj_deps, stage=stage, requests=requests,
                rows=rows, hidden_size=draft.hidden_size, dtype=draft.activation_dtype, phase=phase,
            )
            nodes.append(fused_eh)
            proj_deps = (fused_eh.op_id,)
        proj_n = _emit_draft_gemm_logical(
            op_id=proj_id, deps=proj_deps, stage=stage, layer=-1, requests=requests,
            m=feature_rows, n=out_cols, k=draft.input_width, quant=step_quant,
            category=draft.input_projection_category, phase=phase,
        )
        nodes.append(proj_n)
        last_id = proj_n.op_id
        if tp > 1 and not replicated_fc:
            gathered = _emit_draft_comm_logical(
                op_id=prefix + "features_gather", deps=(last_id,), stage=stage, layer=-1,
                requests=requests, family="allgather", axis="tp", group_size=tp, dim=1,
                src_shape=(feature_rows, out_cols), shape=(feature_rows, draft.hidden_size),
                dtype=draft.activation_dtype, phase=phase,
                sharding=OpShardingContract(
                    group_axis=Slot.of(AxisName("tp")), comm_axis=Slot.of(AxisName("tp")),
                    comm_group_size=Slot.of(tp), steps=Slot.of(tp - 1),
                ),
            )
            nodes.append(gathered)
            last_id = gathered.op_id
        return tuple(nodes), last_id
    return tuple(nodes), proj_id


def build_dspark_shared_kv_layers_logical(
    model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec, runtime: Software,
    *, ctx_ready: str, prefix: str, stage: int, requests: tuple[str, ...],
    feature_rows: int, phase: str, slot_mapping_none: bool,
    layer_slot_specs: Sequence[int | tuple[bool, ...] | None] | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit stacked WKV projection and per-layer norm/RoPE/KV scatter as pure SSA nodes."""
    kv_rank = int(draft.kv_lora_rank or draft.kv_width)
    wkv = _emit_draft_gemm_logical(
        op_id=prefix + "context_wkv_proj", deps=(ctx_ready,), stage=stage, layer=-1,
        requests=requests, m=feature_rows, n=int(draft.layers) * kv_rank, k=draft.hidden_size,
        quant=_draft_gemm_quant(draft_model), category=draft.input_projection_category, phase=phase,
        execution=OpExecutionContract(
            speculation=OpSpeculationContract(draft_layers=Slot.of(int(draft.layers))),
            attention=OpAttentionContract(kv_lora_rank=Slot.of(kv_rank)),
            lowering=OpLoweringContract(context_projection_mode=Slot.of("draft_shared")),
        ),
    )
    nodes: list[LogicalOpNode] = [wkv]
    ctx_ready = wkv.op_id
    if slot_mapping_none:
        return tuple(nodes), ctx_ready
    kv_dtype = str((draft_model.quant.value.kv_dtype if draft_model.quant.present else "") or draft.activation_dtype)
    rope_dim = int(draft.qk_rope_head_dim or 0)
    for lyr in range(int(draft.layers)):
        spec = layer_slot_specs[lyr] if (layer_slot_specs is not None and lyr < len(layer_slot_specs)) else feature_rows
        valid_store_rows = spec if (spec is None or isinstance(spec, int)) else sum(1 for valid in spec if valid)
        if valid_store_rows is None:
            continue
        lnorm = _emit_draft_vector_logical(
            op_id=f"{prefix}l{lyr}.context_kv_norm", deps=(ctx_ready,), stage=stage, layer=lyr,
            requests=requests, shape=(feature_rows, kv_rank), dtype=draft.activation_dtype,
            family="rmsnorm", phase=phase,
        )
        nodes.append(lnorm)
        prev_l = lnorm.op_id
        if rope_dim > 0:
            lrope = _emit_draft_vector_logical(
                op_id=f"{prefix}l{lyr}.context_rope", deps=(prev_l,), stage=stage, layer=lyr,
                requests=requests, shape=(feature_rows, rope_dim), dtype=draft.activation_dtype,
                family="rotary", phase=phase,
            )
            nodes.append(lrope)
            prev_l = lrope.op_id
        if valid_store_rows <= 0:
            ctx_ready = prev_l
            continue
        row_pitch_bytes = _dspark_physical_kv_row_bytes(
            model, draft, draft_model, lyr, runtime, kv_dtype=kv_dtype,
        )
        store_deps = (lnorm.op_id, prev_l) if rope_dim > 0 else (prev_l,)
        lstore = _emit_draft_vector_logical(
            op_id=f"{prefix}l{lyr}.context_kv_store", deps=store_deps, stage=stage, layer=lyr,
            requests=requests, shape=(valid_store_rows, kv_rank), input_dtype=draft.activation_dtype,
            dtype=kv_dtype, family="cache_store", phase=phase,
            execution=OpExecutionContract(
                lowering=OpLoweringContract(context_projection_mode=Slot.of("draft_shared")),
                memory=OpMemoryContract(physical_row_bytes=Slot.of(row_pitch_bytes)),
            ),
        )
        nodes.append(lstore)
        ctx_ready = lstore.op_id
    return tuple(nodes), ctx_ready


def build_dspark_context_prefix_logical(
    model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec, runtime: Software,
    *, previous: str | Sequence[str], prefix: str, stage: int, requests: tuple[str, ...],
    feature_rows: int, phase: str,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit DSpark context feature projection + ``main_norm`` as pure SSA ``LogicalOpNode``s."""
    feat_nodes, proj_id = build_draft_features_logical(
        model, draft, draft_model, draft_model, runtime, previous=previous, prefix=prefix,
        stage=stage, requests=requests, rows=feature_rows, feature_rows=feature_rows,
        tp=int(runtime.parallel.tp), phase=phase,
    )
    main_norm = _emit_draft_vector_logical(
        op_id=prefix + "main_norm", deps=(proj_id,), stage=stage, layer=-1, requests=requests,
        shape=(feature_rows, draft.hidden_size), dtype=draft.activation_dtype,
        family="rmsnorm", phase=phase,
    )
    return (*feat_nodes, main_norm), main_norm.op_id


def _lower_dspark_context_kv_core(
    model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec,
    runtime: Software, *, previous: str | Sequence[str], prefix: str, stage: int,
    requests: tuple[str, ...], feature_rows: int, query_rows: int,
    proposal_views: Sequence[RequestView], prefill: bool, external_context: bool,
    context_prolog_v3: bool, slot_mapping_none: bool = False, machine: Hardware | None = None,
    layer_slot_specs: Sequence[int | tuple[bool, ...] | None] | None = None,
) -> tuple[list[LogicalOpNode], str]:
    if feature_rows <= 0:
        return [], _last_ready(previous)
    phase = "draft_prefill" if prefill else "draft"
    prefix_nodes, ctx_ready = build_dspark_context_prefix_logical(
        model, draft, draft_model, runtime, previous=previous, prefix=prefix,
        stage=stage, requests=requests, feature_rows=feature_rows, phase=phase,
    )
    items: list[LogicalOpNode] = list(prefix_nodes)
    main_norm = items[-1]
    if draft.context_projection_mode == "shared_compressed_kv" or not external_context:
        shared_nodes, ctx_ready = build_dspark_shared_kv_layers_logical(
            model, draft, draft_model, runtime, ctx_ready=ctx_ready,
            prefix=prefix, stage=stage, requests=requests, feature_rows=feature_rows,
            phase=phase, slot_mapping_none=slot_mapping_none, layer_slot_specs=layer_slot_specs,
        )
        items.extend(shared_nodes)
        return items, ctx_ready
    per_layer_valid: list[int | tuple[bool, ...] | None] = (
        [None] * int(draft.layers)
        if slot_mapping_none
        else list(layer_slot_specs) if layer_slot_specs is not None
        else [feature_rows] * int(draft.layers)
    )
    if slot_mapping_none or all(v is None for v in per_layer_valid):
        if query_rows:
            qr_node, ctx_ready = emit_context_query_ready_logical(
                deps=(ctx_ready,), rows=feature_rows, query_rows=query_rows, prefix=prefix, draft=draft,
                common={"stage": stage, "layer": -1, "requests": requests, "phase": phase},
            )
            items.append(qr_node)
        return items, ctx_ready
    from mindie_agent.sim.catalog.context_parallel import cp_interleave

    has_explicit_slots = any(
        v is None or isinstance(v, Sequence) or (isinstance(v, int) and v < feature_rows)
        for v in per_layer_valid
    )
    rows_by_view = [
        int(v.global_q_len or v.q_len) if prefill
        else max(int(v.q_len), int(v.draft_proposal_tokens) + 1)
        for v in proposal_views
    ]
    requires_staging_scatter = draft_cache_requires_prolog_v3_scatter(
        model, runtime=runtime, machine=machine, draft=draft, parallel=runtime.parallel,
    )
    contexts = [view.context for view in proposal_views]
    block = cp_interleave(Slot.of(runtime))
    rank_rows_by_layer: tuple[int, ...] | None = None
    if draft.attention_kind == "mla" and str(draft_model.kv_dtype).lower() in {"fp8_e4m3", "int8"}:
        rank_rows = owned_scatter_rows(
            feature_rows, rows_by_view, proposal_views, contexts, runtime.parallel, block,
        )
        rank_rows_by_layer = tuple(
            _layer_owned_rows(
                per_layer_valid[layer] if has_explicit_slots else None,
                rows=feature_rows, rank_rows=rank_rows, rows_by_view=rows_by_view,
                views=proposal_views, contexts=contexts, parallel=runtime.parallel, block=block,
            )
            for layer in range(draft.layers)
        )
    prep_nodes, prepared_ready = prepare_draft_context_logical(
        projection=main_norm, model=draft_model, draft=draft, rows=feature_rows,
        query_rows=query_rows, prefix=prefix, stage=stage, requests=requests,
        parallel=runtime.parallel, rows_by_view=rows_by_view, views=proposal_views,
        contexts=contexts, block=block, use_prolog_v3=context_prolog_v3,
        layer_slot_valid_rows=per_layer_valid if has_explicit_slots else None,
        requires_staging_scatter=requires_staging_scatter,
    )
    items.extend(prep_nodes)
    if rank_rows_by_layer is not None:
        return list(reconcile_dspark_context_kv_c8_logical(
            items, draft=draft, draft_model=draft_model,
            rank_rows_by_layer=rank_rows_by_layer,
        )), prepared_ready
    return items, prepared_ready


def reconcile_dspark_context_kv_c8_logical(
    nodes: Sequence[LogicalOpNode], *, draft: DraftSpec, draft_model: ModelSpec,
    rank_rows_by_layer: tuple[int, ...],
) -> tuple[LogicalOpNode, ...]:
    """Reconcile BF16 context KV writes with the declared C8 row format on pure SSA nodes."""
    from mindie_agent.sim.catalog.cache import packed_region_row_bytes

    plans = tuple(draft_model.layer_plans or ())
    plan = Slot.of(plans[0]) if plans else EMPTY_SLOT
    kv_width = int(draft.kv_lora_rank + draft.qk_rope_head_dim)
    c8_row_bytes = int(packed_region_row_bytes(draft_model, "mla_kv", kv_width, plan=plan, phase="draft"))
    bf16_row_bytes = kv_width * int(dtype_bytes("bf16"))
    if c8_row_bytes <= 0 or c8_row_bytes == bf16_row_bytes:
        return tuple(nodes)
    dtype = parse_dtype_code(str(draft_model.kv_dtype).lower())
    result: list[LogicalOpNode] = []
    for node in nodes:
        if not node.op_id.endswith((".mla_prolog_v3", ".kv_scatter")):
            result.append(node)
            continue
        rank_rows = rank_rows_by_layer[node.layer_idx]
        quant = replace(node.quant, kv_cache_dtype=Slot.of(dtype))
        memory = replace(node.execution.memory, kv_row_bytes=Slot.of(float(c8_row_bytes)))
        execution = replace(node.execution, memory=memory)
        if node.op_id.endswith(".mla_prolog_v3"):
            result.append(replace(node, quant=quant, execution=execution))
        else:
            outputs = tuple(
                replace(spec, dtype=dtype, logical_bytes=rank_rows * c8_row_bytes) if idx == 0 else spec
                for idx, spec in enumerate(node.logical_outputs)
            )
            result.append(replace(
                node, logical_outputs=outputs, quant=quant, execution=execution,
                sharding=replace(node.sharding, rank_owned_rows=Slot.of(rank_rows)),
            ))
    return tuple(result)


def _lmhead_tp_pad_rows(runtime: Software, valid_rows: int, *, max_k: int) -> int:
    if max_k <= 0:
        return valid_rows
    enabled = (
        runtime.parallel.linear_sharding.width("logits") > 1
        or runtime.sharding_overrides.lmhead_tp_size > 1
    )
    if not enabled:
        return valid_rows
    max_seqs = runtime.max_num_seqs
    return max(valid_rows, max_seqs * max_k) if max_seqs > 0 else valid_rows


def build_draft_candidate_scatter_logical(
    prefix: str, *deps: str, rows: int, width: int, stage: int, requests: tuple[str, ...], phase: str,
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
) -> tuple[LogicalOpNode, ...]:
    """Emit draft candidate logits scatter as a pure SSA ``LogicalOpNode``."""
    return (_emit_draft_vector_logical(
        op_id=prefix + "logits_scatter", deps=deps, stage=stage, layer=-1, requests=requests,
        shape=(rows, width), dtype="fp32", family="elementwise", phase=phase, ports=ports,
    ),)


def build_block_scorer_logical(
    draft: DraftSpec, model: ModelSpec, *, body_ready: str, logits_ready: str,
    rows: int, steps: int, probabilistic: bool, prefix: str, stage: int, requests: tuple[str, ...], phase: str,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit DFlash2 block-scorer nodes (topk, hidden proj, scores, walk, scatter) as pure SSA."""
    scorer = draft.block_scorer.value
    topk = min(scorer.candidate_topk, model.vocab_size)
    candidate_shape = (rows, topk)
    candidate_ids, candidate_scores = PortName("indices"), PortName("values")
    realized_scores, sampled_tokens = PortName("realized_scores"), PortName("tokens")
    act_dt = parse_dtype_code(draft.activation_dtype)
    cand_outputs = (
        TensorGeometry(candidate_scores, dtype=Slot.of(act_dt), shape=Slot.of(candidate_shape)),
        TensorGeometry(candidate_ids, dtype=Slot.of(DTypeCode.INT64), shape=Slot.of(candidate_shape)),
    )
    candidates = _emit_draft_vector_logical(
        op_id=prefix + "candidate_topk", deps=(logits_ready,), stage=stage, layer=-1, requests=requests,
        src_shape=(rows, model.vocab_size), shape=candidate_shape, dtype=draft.activation_dtype,
        family="topk", phase=phase, output_ports=cand_outputs,
        ports=OpPortContract(primary_output=Slot.of(candidate_ids), tensor_outputs=cand_outputs),
    )
    hidden = _emit_draft_gemm_logical(
        op_id=prefix + "selector_hidden_projection", deps=(body_ready,), stage=stage, layer=-1,
        requests=requests, m=rows, n=scorer.rank, k=draft.hidden_size, quant=_draft_gemm_quant(model),
        category="linear_param_bf16", phase=phase, sharding=OpShardingContract(replicated=Slot.of(True)),
    )
    scores_out = (TensorGeometry(PortName("scores"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of((rows, topk, topk))),)
    scores = _emit_draft_vector_logical(
        op_id=prefix + "selector_scores", deps=(candidates.op_id, hidden.op_id), stage=stage, layer=-1,
        requests=requests, shape=(rows, topk, topk), dtype="fp32", family="elementwise", phase=phase,
        output_ports=scores_out,
        ports=OpPortContract(
            input_bindings=Slot.of((
                PortBindingRecord(NodeId(candidates.op_id), candidate_ids),
                PortBindingRecord(NodeId(candidates.op_id), candidate_scores),
            )),
            tensor_outputs=scores_out,
        ),
    )
    walk_outs = (
        TensorGeometry(sampled_tokens, dtype=Slot.of(DTypeCode.INT64), shape=Slot.of((rows,))),
        TensorGeometry(realized_scores, dtype=Slot.of(DTypeCode.FP32), shape=Slot.of(candidate_shape)),
    )
    walk = _emit_draft_vector_logical(
        op_id=prefix + "selector_walk", deps=(scores.op_id, candidates.op_id), stage=stage, layer=-1,
        requests=requests, shape=candidate_shape, dtype="fp32", family="sampling", phase=phase,
        extra_outputs=walk_outs, ports=OpPortContract(tensor_outputs=walk_outs),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("_selector_walk_kernel_ascend"))),
            speculation=OpSpeculationContract(
                draft_proposal_tokens=Slot.of(steps), consumes_rng=Slot.of(probabilistic),
            ),
        ),
    )
    nodes: list[LogicalOpNode] = [candidates, hidden, scores, walk]
    if not probabilistic:
        return tuple(nodes), walk.op_id
    (scatter,) = build_draft_candidate_scatter_logical(
        prefix, walk.op_id, candidates.op_id, rows=rows, width=topk, stage=stage, requests=requests, phase=phase,
        ports=OpPortContract(
            input_bindings=Slot.of((
                PortBindingRecord(NodeId(walk.op_id), realized_scores),
                PortBindingRecord(NodeId(candidates.op_id), candidate_ids),
            )),
            tensor_outputs=(
                TensorGeometry(
                    sampled_tokens, dtype=Slot.of(DTypeCode.INT64), shape=Slot.of((rows,)),
                    producer=Slot.of(NodeId(walk.op_id)), producer_port=Slot.of(sampled_tokens),
                ),
            ),
        ),
    )
    nodes.append(scatter)
    return tuple(nodes), scatter.op_id


def _draft_sample_method(runtime: Software) -> str:
    """Resolve normalized draft token sampling mode from typed ``Software.speculative_input``."""
    return runtime.speculative_input.draft_sample_method.strip().lower()


def build_dspark_proposal_head_logical(
    model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec, runtime: Software,
    proposal_views: Sequence[RequestView], *, body_ready: str, logits_ready: str,
    base_rows: int, k_steps: int, spec_method: str, prefix: str, stage: int,
    requests: tuple[str, ...], phase: str = "draft", per_req_ks: Sequence[int] | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit DSpark/DFlash/DFlash2 post-logits Markov, scorer, confidence & sampling nodes as pure SSA."""
    batch_seqs = max(1, len(proposal_views))
    req_ks = tuple(int(k) for k in per_req_ks) if per_req_ks is not None else (int(k_steps),) * batch_seqs
    draft_vocab = int(draft.vocab_size or draft_model.vocab_size)
    target_vocab = int(model.vocab_size)
    probabilistic = _draft_sample_method(runtime) == "probabilistic"
    if draft.scorer_variant == "dflash2":
        return build_block_scorer_logical(
            draft, draft_model, body_ready=body_ready, logits_ready=logits_ready,
            rows=base_rows, steps=k_steps, probabilistic=probabilistic,
            prefix=prefix, stage=stage, requests=requests, phase=phase,
        )
    run_confidence = bool(draft.confidence_executes or (runtime.dspark.present and runtime.dspark.value.confidence))
    nodes: list[LogicalOpNode] = []
    if draft.markov_rank > 0 and spec_method not in _DFLASH_SPEC_METHODS:
        prev_sample: str | None = None
        draft_q = _draft_gemm_quant(draft_model)
        replicated = OpShardingContract(replicated=Slot.of(True))
        for m_step in range(k_steps):
            step_seqs = len(proposal_views) if spec_method in _DSPARK_SPEC_METHODS else sum(1 for w in req_ks if w > m_step)
            if step_seqs <= 0:
                continue
            step_deps = (logits_ready,) if prev_sample is None else (logits_ready, prev_sample)
            lookup = _emit_draft_vector_logical(
                op_id=f"{prefix}markov_lookup_{m_step}", deps=step_deps, stage=stage, layer=-1, requests=requests,
                shape=(step_seqs, draft.markov_rank), dtype=draft.activation_dtype, family="embedding", phase=phase,
                sharding=replicated,
                execution=OpExecutionContract(token_work=OpTokenWorkContract(embedding_role=Slot.of("markov"))),
            )
            markov = _emit_draft_gemm_logical(
                op_id=f"{prefix}markov_gemm_{m_step}", deps=(lookup.op_id,), stage=stage, layer=-1,
                requests=requests, m=step_seqs, n=draft_vocab, k=draft.markov_rank,
                quant=draft_q, category="lm_head", phase=phase, family="logits", sharding=replicated,
            )
            correction = _emit_draft_vector_logical(
                op_id=f"{prefix}markov_bias_{m_step}", deps=(logits_ready, markov.op_id), stage=stage, layer=-1,
                requests=requests, shape=(step_seqs, draft_vocab), dtype=draft.activation_dtype,
                family="elementwise", phase=phase,
                execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Add")))),
            )
            nodes.extend((lookup, markov, correction))
            cur = correction.op_id
            if probabilistic and draft_vocab < target_vocab:
                scatter = _emit_draft_vector_logical(
                    op_id=f"{prefix}d2t_scatter_{m_step}", deps=(cur,), stage=stage, layer=-1, requests=requests,
                    shape=(step_seqs, target_vocab), dtype="fp32", family="elementwise", phase=phase,
                    execution=OpExecutionContract(speculation=OpSpeculationContract(draft_vocab_size=Slot.of(draft_vocab))),
                )
                nodes.append(scatter)
                cur = scatter.op_id
            if run_confidence:
                conf_width = draft.confidence_input_width or (
                    draft.hidden_size + draft.markov_rank * draft.confidence_head_with_markov.value_or(True)
                )
                conf = _emit_draft_vector_logical(
                    op_id=f"{prefix}confidence_{m_step}", deps=(cur,), stage=stage, layer=-1, requests=requests,
                    shape=(step_seqs * conf_width,), dtype=model.activation_dtype, family="confidence", phase=phase,
                )
                nodes.append(conf)
                cur = conf.op_id
            samp_vocab = target_vocab if (probabilistic and draft_vocab < target_vocab) else draft_vocab
            sample = _emit_draft_vector_logical(
                op_id=f"{prefix}sample_{m_step}", deps=(cur,), stage=stage, layer=-1, requests=requests,
                shape=(step_seqs * samp_vocab,), dtype="fp32", family="sampling", phase=phase,
                execution=OpExecutionContract(speculation=OpSpeculationContract(consumes_rng=Slot.of(probabilistic))),
            )
            nodes.append(sample)
            prev_sample = sample.op_id
        return tuple(nodes), prev_sample or logits_ready
    sample = _emit_draft_vector_logical(
        op_id=prefix + "sample", deps=(logits_ready,), stage=stage, layer=-1, requests=requests,
        shape=(base_rows * draft_vocab,), dtype="fp32", family="sampling", phase=phase,
        execution=OpExecutionContract(speculation=OpSpeculationContract(consumes_rng=Slot.of(probabilistic))),
    )
    nodes.append(sample)
    if draft.kind == "dflash" and probabilistic:
        (scatter,) = build_draft_candidate_scatter_logical(
            prefix, logits_ready, sample.op_id, rows=base_rows, width=draft_vocab,
            stage=stage, requests=requests, phase=phase,
        )
        nodes.append(scatter)
        return tuple(nodes), scatter.op_id
    return tuple(nodes), sample.op_id


def build_ar_sample_tail_logical(
    model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec, *, previous: str, prefix: str,
    stage: int, sampled_requests: tuple[str, ...], selected_rows: int, phase: str = "draft",
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit AR/EAGLE post-logits d2t scatter + sampling nodes as pure SSA ``LogicalOpNode``s."""
    if not selected_rows:
        return (), previous
    draft_vocab = int(draft.vocab_size or draft_model.vocab_size)
    target_vocab = int(model.vocab_size)
    nodes: list[LogicalOpNode] = []
    if draft.kind in {"eagle", "eagle3"} and draft_vocab < target_vocab:
        scratch = _emit_draft_vector_logical(
            op_id=prefix + "d2t_scatter", deps=(previous,), stage=stage, layer=-1,
            requests=sampled_requests, src_shape=(selected_rows, draft_vocab),
            shape=(selected_rows, target_vocab), dtype="fp32", family="elementwise", phase=phase,
            execution=OpExecutionContract(speculation=OpSpeculationContract(draft_vocab_size=Slot.of(draft_vocab))),
        )
        nodes.append(scratch)
        previous = scratch.op_id
    sample = _emit_draft_vector_logical(
        op_id=prefix + "sample", deps=(previous,), stage=stage, layer=-1, requests=sampled_requests,
        shape=(selected_rows * (target_vocab if draft_vocab < target_vocab else draft_vocab),),
        dtype="fp32", family="sampling", phase=phase,
    )
    nodes.append(sample)
    return tuple(nodes), sample.op_id


def _proposal_view(
    view: RequestView, *, prefill: bool, serial: bool, step: int, draft_cap: int,
    sample_from_anchor: bool = True, next_k: int | None = None, multi_module: bool = False,
) -> RequestView:
    if prefill:
        q_len = int(view.q_len)
        raw_ctx = int(view.context)
    elif serial:
        if step == 0 or multi_module:
            q_len = _verify_query_len(view)
            raw_ctx = int(view.context)
        else:
            q_len = 1
            advance = int(view.draft_advanced_tokens or 0)
            if advance <= 0:
                # V2 passes a scheduled sequence-length upper bound when
                # the device's post-rejection count is unavailable.
                advance = _verify_query_len(view)
            raw_ctx = int(view.context) + advance + (step - 1)
    else:
        eff_k = int(next_k) if (next_k is not None and int(next_k) > 0) else int(view.draft_proposal_tokens)
        q_len = eff_k + (0 if sample_from_anchor else 1)
        raw_ctx = int(view.context)
    eff_ctx = min(raw_ctx, max(0, draft_cap - q_len)) if draft_cap > 0 else raw_ctx
    return replace(
        view, q_len=q_len, samples=not prefill,
        phase="prefill" if prefill else "decode",
        context=eff_ctx, draft_verify=False, draft_proposal_tokens=0,
    )


def _draft_step_runtime(
    runtime: Software, draft: DraftSpec, proposal_views: tuple[RequestView, ...],
    global_proposals: tuple[RequestView, ...], rows: int, *, replay_scope: str,
    external_context: bool, draft_model: ModelSpec | None = None, keep_draft_sp: bool = False,
    step: int = 0, decode_query_len: int = 1,
) -> tuple[Software, _ImplementationSelections, str]:
    req_sizes = runtime.decode_cudagraph_capture_request_sizes or None
    cap_mode, eligible_sizes = resolve_ar_draft_capture_mode(
        runtime, draft, step=step, decode_query_len=decode_query_len, decode_request_sizes=req_sizes,
    )
    if req_sizes is not None and proposal_views and len(proposal_views) not in eligible_sizes and cap_mode in {"full", "full_and_piecewise"}:
        cap_mode = "piecewise" if cap_mode == "full_and_piecewise" else "none"
    full_eligible = (
        replay_scope != "none" and cap_mode in {"full", "full_and_piecewise"}
        and decode_query_len == 1 and step > 0 and bool(proposal_views)
        and all(view.phase == "decode" for view in proposal_views)
        and (len(proposal_views) in eligible_sizes if req_sizes is not None else rows in runtime.graph_capture_keys)
    )
    eff_scope = (
        "none" if cap_mode == "none" else "piecewise" if cap_mode == "piecewise"
        else "full" if full_eligible else replay_scope
    )
    from ..graph import GraphPolicy

    graph = GraphPolicy()
    if replay_scope == "none":
        eff_scope = "none"
    elif graph.boundary(runtime) is not None and cap_mode != "none" and not full_eligible:
        _, eff_scope = graph.select(proposal_views, runtime)
        if cap_mode == "piecewise" and eff_scope == "full":
            eff_scope = "piecewise"
    resolved: tuple[Software, _ImplementationSelections] = resolve(
        runtime, proposal_views, padded_tokens=rows, replay_scope=eff_scope,
        global_views=global_proposals, model_scope="draft",
    )
    from mindie_agent.sim.prediction.frontend.features import mark_analytical_runtime
    resolved_runtime, selections = resolved
    analytical = (
        {"selector": str(record.get("selector")), "coverage": "analytical_semantic_work"}
        for record in selections if record.get("coverage") == "analytical_semantic_work"
    )
    selected_runtime = mark_analytical_runtime(resolved_runtime, analytical)
    if external_context and draft.attention_kind == "mla":
        selected_runtime = _independent_draft_runtime(selected_runtime, selections, draft_model=draft_model)
    elif cap_mode != str(selected_runtime.graph_capture_mode or "none").lower():
        selected_runtime = replace(selected_runtime, graph_capture_mode=cap_mode)
    if external_context and not draft.dcp_sharded and selected_runtime.parallel.cp > 1:
        parallel = selected_runtime.parallel
        selected_runtime = replace(
            selected_runtime,
            parallel=_replace_draft_environment(parallel, cp=Slot.of(1), cp_plan="pcp" if parallel.pcp > 1 else "none"),
        )
    target_only = {"force_eplb_source"} if keep_draft_sp else {"force_eplb_source", "sequence_parallel"}
    has_essence_sp = (
        not keep_draft_sp and selected_runtime.engine_feature_essence.present
        and selected_runtime.engine_feature_essence.value.sequence_parallel.enabled
    )
    sharding = selected_runtime.sharding_overrides
    clear_sharding = (
        sharding.force_eplb_mode != "off"
        or bool(sharding.force_eplb_transport)
        or (not keep_draft_sp and sharding.sp_enabled.value_or(False))
    )
    if target_only & selected_runtime.kernels.keys() or has_essence_sp or clear_sharding:
        updated_essence = (
            Slot.of(replace(
                selected_runtime.engine_feature_essence.value,
                sequence_parallel=replace(selected_runtime.engine_feature_essence.value.sequence_parallel, enabled=False),
            )) if has_essence_sp else selected_runtime.engine_feature_essence
        )
        updated_sharding = replace(
            sharding,
            force_eplb_mode="off",
            force_eplb_transport="",
            sp_enabled=EMPTY_SLOT if not keep_draft_sp else sharding.sp_enabled,
        )
        selected_runtime = replace(
            selected_runtime,
            kernels={k: v for k, v in selected_runtime.kernels.items() if k not in target_only},
            sharding_overrides=updated_sharding,
            engine_feature_essence=updated_essence,
        )
    return selected_runtime, selections, eff_scope


def build_draft_proposal_transfer_logical(
    *, deps: tuple[str, ...], total_proposals: int, pp: int,
    requests: tuple[str, ...], rows_by_request: Mapping[str, int],
) -> tuple[LogicalOpNode, ...]:
    """Emit the PP>1 ``draft_proposal_transfer`` terminal node as a pure SSA ``LogicalOpNode``."""
    xfer = _emit_draft_comm_logical(
        op_id="draft_proposal_transfer", deps=deps, stage=pp - 1, layer=-1, requests=requests,
        family="pp_p2p", axis="pp", shape=(total_proposals,), dtype="int64", phase="draft", component_exit=True,
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("pp")), comm_axis=Slot.of(AxisName("pp")),
            source_stage=Slot.of(pp - 1), destination_stage=Slot.of(0),
        ),
    )
    return tag_draft_nodes_logical((xfer,), rows_by_request)


def _build_draft_region(
    items: Sequence[LogicalOpNode], views: Sequence[RequestView], runtime: Software,
    dtype: str, rows: int, selections: _ImplementationSelections, *,
    replay_scope: str, step: int = 0, module_index: Slot[int] = EMPTY_SLOT,
) -> LogicalDraftRegion:
    if replay_scope != "none":
        items, _ = insert_representations_logical(items, runtime, dtype)
    tagged = tag_draft_nodes_logical(
        items, {v.request_id: v.q_len for v in views}, step=step, module_index=module_index,
    )
    fields = tuple(freeze_native_fields(record) for record in selections)
    return LogicalDraftRegion(tagged, runtime, dtype, rows, fields, replay_scope=replay_scope)


def _append_dspark_prefill_propose(
    regions: list[LogicalDraftRegion], previous: str, *, frontend: _SpeculationLogicalFrontend, model: ModelSpec,
    draft: DraftSpec, draft_model: ModelSpec, runtime: Software, boot_views: Sequence[RequestView],
    widths: Mapping[str, int], sample_from_anchor: bool, draft_cap: int, replay_scope: str,
    external_context: bool, stage: int, replica: int, machine: Hardware | None, spec_method: str,
) -> str:
    per_req_ks = tuple(
        _draft_spec_mod.validate_fia_speculative_tokens(int(widths[str(v.request_id)])) for v in boot_views
    )
    boot_k = max(per_req_ks, default=0)
    extra = 0 if sample_from_anchor else 1
    b_proposals = tuple(
        replace(
            v, q_len=req_k + extra,
            context=(
                min(int(v.context) + int(v.global_q_len or v.q_len), max(0, draft_cap - (req_k + extra)))
                if draft_cap > 0 else (int(v.context) + int(v.global_q_len or v.q_len))
            ),
            samples=True, phase="decode", draft_verify=False, draft_proposal_tokens=0,
        )
        for v, req_k in zip(boot_views, per_req_ks, strict=True)
    )
    b_valid = sum(v.q_len for v in b_proposals)
    b_rt, b_sels, b_scope = _draft_step_runtime(
        runtime, draft, b_proposals, b_proposals, b_valid, replay_scope=replay_scope,
        external_context=external_context, draft_model=draft_model, keep_draft_sp=False, step=0, decode_query_len=b_valid,
    )
    b_prefix = "draft_prefill_propose."
    indices = (
        build_dspark_swa_indices_logical(draft, b_proposals, prefix=b_prefix, stage=stage, rows=b_valid)
        if uses_dspark_swa_indices(draft, runtime.parallel.cp) else None
    )
    b_raw, previous = frontend.body_logical(
        draft_model, b_rt, _swa_body_views(draft, b_proposals), prefix=b_prefix, ready=previous,
        tokens=b_valid, mode="draft", stages=(stage,) * draft_model.layers, global_tokens=b_valid,
        replica=replica, machine=machine, draft_attention_indices=indices.op_id if indices is not None else "",
    )
    b_items: list[LogicalOpNode] = ([indices] if indices is not None else []) + list(b_raw)
    previous = _append_dspark_decode_head(
        b_items, frontend, model, draft, draft_model, draft_model, runtime, b_rt, b_proposals, previous,
        prefix=b_prefix, stage=stage, requests=tuple(v.request_id for v in b_proposals),
        body_input_rows=b_valid, k_steps=boot_k, spec_method=spec_method, hc_collapsed=False,
        phase="draft", base_rows_override=sum(per_req_ks), per_req_ks=per_req_ks,
    )
    regions.append(_build_draft_region(
        b_items, b_proposals, b_rt, draft_model.activation_dtype, b_valid, b_sels, replay_scope=b_scope,
    ))
    return previous


def _lower_dspark_prefill_program(
    frontend: _SpeculationLogicalFrontend, model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec,
    runtime: Software, active: Sequence[RequestView], ready: str | Sequence[str], *,
    external_context: bool, context_prolog_v3: bool, slot_mapping_none: bool,
    sample_from_anchor: bool, draft_cap: int, replica: int, replay_scope: str,
    machine: Hardware | None, spec_method: str, assembly: str, widths: Mapping[str, int],
) -> _LogicalDraftProgramResult:
    """PCP=1 prompt-init context-KV prepare + optional service prefill-propose for DSpark."""
    stage = runtime.parallel.pp - 1
    proposal_views = tuple(
        replace(v, q_len=int(v.global_q_len or v.q_len), phase="prefill", samples=False, draft_verify=False, draft_proposal_tokens=0)
        for v in active
    )
    feature_rows = sum(v.q_len for v in proposal_views)
    requests = tuple(v.request_id for v in proposal_views)
    selected_runtime, selections, eff_scope = _draft_step_runtime(
        runtime, draft, proposal_views, proposal_views, feature_rows, replay_scope=replay_scope,
        external_context=external_context, draft_model=draft_model, keep_draft_sp=False, step=0, decode_query_len=feature_rows,
    )
    items, previous = _lower_dspark_context_kv_core(
        model, draft, draft_model, selected_runtime, previous=ready, prefix="draft_prefill.", stage=stage,
        requests=requests, feature_rows=feature_rows, query_rows=0, proposal_views=proposal_views,
        prefill=True, external_context=external_context, context_prolog_v3=context_prolog_v3,
        slot_mapping_none=slot_mapping_none, machine=machine,
    )
    regions: list[LogicalDraftRegion] = [_build_draft_region(
        items, proposal_views, selected_runtime, draft_model.activation_dtype, feature_rows, selections,
        replay_scope=eff_scope,
    )]
    boot_views = tuple(v for v in active if v.samples and int(widths.get(str(v.request_id), 0) or 0) > 0)
    last_active = None
    if assembly == "service" and boot_views and not slot_mapping_none:
        previous = _append_dspark_prefill_propose(
            regions, previous, frontend=frontend, model=model, draft=draft, draft_model=draft_model,
            runtime=runtime, boot_views=boot_views, widths=widths, sample_from_anchor=sample_from_anchor,
            draft_cap=draft_cap, replay_scope=replay_scope, external_context=external_context,
            stage=stage, replica=replica, machine=machine, spec_method=spec_method,
        )
        last_active = (len(regions) - 1, previous)
    return regions, previous, last_active


def build_draft_embedding_logical(
    draft: DraftSpec, *, previous: str | Sequence[str], prefix: str, stage: int,
    requests: tuple[str, ...], rows: int, tp: int = 1, phase: str = "draft",
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit draft vocab embedding (and optional TP allreduce) as pure SSA ``LogicalOpNode``s."""
    nodes = standard_vocab_embedding_logical(
        deps=_ready_deps(previous), requests=requests, phase=phase, dtype=draft.activation_dtype,
        tp=tp, rows=rows, hidden=draft.hidden_size, stage=stage, prefix=prefix,
    )
    return nodes, nodes[-1].op_id


def build_keypool_state_carry_logical(
    draft: DraftSpec, *, carry_dep: str, prefix: str, stage: int,
    shared_kpool_layers: Sequence[int], requests: tuple[str, ...], phase: str,
) -> tuple[LogicalOpNode, ...]:
    """Emit zero-launch keypool state-carry ``LogicalOpNode``s for MTP shared-kpool layers."""
    deps = (carry_dep,) if carry_dep else ()
    carry_edges = Slot.of((ControlEdgeRecord(NodeId(carry_dep)),)) if carry_dep else EMPTY_SLOT
    return tuple(
        _emit_draft_vector_logical(
            op_id=f"{prefix}s{stage}.l{lyr}.keypool_state_carry", deps=deps, stage=stage, layer=lyr,
            requests=requests, shape=(0,), dtype=draft.activation_dtype, family="cache_store", phase=phase,
            control_deps=deps, ports=OpPortContract(control_edges=carry_edges, materialized=Slot.of(False)),
            execution=OpExecutionContract(lowering=OpLoweringContract(launch_count=Slot.of(0))),
        )
        for lyr in shared_kpool_layers
    )


def wire_keypool_state_carry_logical(
    body_nodes: Sequence[LogicalOpNode], carry_nodes: Sequence[LogicalOpNode],
) -> tuple[LogicalOpNode, ...]:
    """Attach zero-launch keypool state-carry control edges onto each layer's first attention node."""
    if not carry_nodes:
        return tuple(body_nodes)
    carry_by_layer = {node.layer_idx: node for node in carry_nodes}
    patched: list[LogicalOpNode] = []
    wired_layers: set[int] = set()
    for item in body_nodes:
        if item.layer_idx in carry_by_layer and item.layer_idx not in wired_layers and item.semantic_kind == "attention":
            carry_id = carry_by_layer[item.layer_idx].op_id
            existing_edges = item.ports.control_edges.value_or(())
            item = replace(
                item, data_deps=(*item.data_deps, carry_id), control_deps=(*item.control_deps, carry_id),
                ports=replace(item.ports, control_edges=Slot.of((*existing_edges, ControlEdgeRecord(NodeId(carry_id))))),
            )
            wired_layers.add(item.layer_idx)
        patched.append(item)
    return tuple(patched)


def _lower_dspark_draft_program(
    frontend: _SpeculationLogicalFrontend, model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec,
    runtime: Software, active: Sequence[RequestView], all_active: Sequence[RequestView],
    ready: str | Sequence[str], *, prefill: bool, external_context: bool, context_prolog_v3: bool,
    replica: int, replay_scope: str, machine: Hardware | None, spec_method: str,
    assembly: str = "service", next_proposal_widths: Mapping[str, int] | None = None,
) -> _LogicalDraftProgramResult:
    """[Cohesive-Pipeline] Lower the Dspark draft program from request geometry through proposal replay."""
    stage = runtime.parallel.pp - 1
    draft_cap = _effective_draft_context_cap(draft, runtime)
    eager_draft = _draft_enforce_eager(runtime)
    slot_mapping_none = False
    widths = dict(next_proposal_widths or {})
    sample_from_anchor = _dspark_sample_from_anchor(draft, runtime, spec_method)
    if prefill:
        return _lower_dspark_prefill_program(
            frontend, model, draft, draft_model, runtime, active, ready,
            external_context=external_context, context_prolog_v3=context_prolog_v3,
            slot_mapping_none=slot_mapping_none,
            sample_from_anchor=sample_from_anchor, draft_cap=draft_cap,
            replica=replica, replay_scope=replay_scope, machine=machine,
            spec_method=spec_method, assembly=assembly, widths=widths,
        )
    k_steps = max((int(widths.get(str(v.request_id), 0) or v.draft_proposal_tokens) for v in all_active), default=0)
    if k_steps <= 0:
        return [], _last_ready(ready), None
    k_steps = _draft_spec_mod.validate_fia_speculative_tokens(k_steps)

    def _req_k(view: RequestView) -> int:
        width = widths.get(str(view.request_id))
        return view.draft_proposal_tokens if width is None else int(width)

    dflash = draft.kind == "dflash"
    proposal_views = tuple(
        _proposal_view(v, prefill=False, serial=False, step=0, draft_cap=draft_cap,
                       sample_from_anchor=sample_from_anchor, next_k=k_steps if dflash else _req_k(v))
        for v in active
    )
    global_proposals = tuple(
        _proposal_view(v, prefill=False, serial=False, step=0, draft_cap=draft_cap,
                       sample_from_anchor=sample_from_anchor, next_k=k_steps if dflash else _req_k(v))
        for v in all_active
    )
    q_valid = sum(v.q_len for v in proposal_views)
    feature_rows = sum(_verify_query_len(v) for v in active)
    use_draft_sp = _draft_sp_enabled(runtime, draft, is_dspark=True)
    tp = _resolve_draft_tp(runtime, draft)
    eff_cap_mode, _ = resolve_ar_draft_capture_mode(runtime, draft, step=0, decode_query_len=max(1, q_valid))
    capture_eligible = not eager_draft and replay_scope != "none" and eff_cap_mode not in {"none", "eager"}
    b_cap = _draft_capture_bucket(runtime, q_valid) if capture_eligible else 0
    dspark_contract = _draft_spec_mod.SpeculativeExecutionContract(
        archetype="dspark", spec_method=spec_method if spec_method in _DSPARK_SPEC_METHODS else "dspark",
        num_speculative_tokens=k_steps, requires_draft_spec=True, neural_draft_forwards=1,
        requires_draft_prepare=True, draft_tp=tp, sample_from_anchor=sample_from_anchor,
    )
    schedule_views = tuple(replace(v, next_draft_proposal_tokens=Slot.of(_req_k(v))) for v in active)
    schedule = dspark_contract.build_step_schedule(schedule_views, capture_bucket=b_cap)
    body_rows = max(q_valid, b_cap)
    q_phys = (
        schedule.physical_draft_sp_rows[0]
        if (use_draft_sp and schedule.physical_draft_sp_rows and schedule.body_q_len_per_step == (q_valid,))
        else (tp * math.ceil(body_rows / tp) if use_draft_sp else body_rows)
    )
    hc_collapse_before = _hc_collapse_before_sp_gather(draft, runtime)
    selected_runtime, selections, eff_scope = _draft_step_runtime(
        runtime, draft, proposal_views, global_proposals, q_phys, replay_scope=replay_scope,
        external_context=external_context, draft_model=draft_model, keep_draft_sp=use_draft_sp,
        step=0, decode_query_len=q_phys,
    )
    requests = tuple(v.request_id for v in proposal_views)
    prefix = "draft0."
    items: list[LogicalOpNode] = []
    layer_slot_specs: list[int | tuple[bool, ...] | None] | None = None
    if dflash and proposal_views and not slot_mapping_none:
        valid_slots = tuple(
            row < (view.draft_advanced_tokens or _verify_query_len(view))
            for view in active for row in range(_verify_query_len(view))
        )
        layer_slot_specs = [valid_slots for _ in draft.layer_plans]
    context_items, body_ready = _lower_dspark_context_kv_core(
        model, draft, draft_model, selected_runtime, previous=ready, prefix=prefix, stage=stage,
        requests=requests, feature_rows=feature_rows, query_rows=0 if dflash else body_rows,
        proposal_views=active, prefill=False, external_context=external_context,
        context_prolog_v3=context_prolog_v3,
        slot_mapping_none=slot_mapping_none, machine=machine, layer_slot_specs=layer_slot_specs,
    )
    items.extend(context_items)
    has_query_embedding = any(
        item.op_id == body_ready and item.semantic_kind == "embedding" for item in context_items
    )
    if draft.kind in {"dflash", "dspark"} and body_rows and not has_query_embedding:
        emb_nodes, body_ready = build_draft_embedding_logical(
            draft, previous=body_ready, prefix=prefix, stage=stage,
            requests=requests, rows=body_rows, tp=tp, phase="draft",
        )
        items.extend(emb_nodes)
    indices = (
        build_dspark_swa_indices_logical(draft, proposal_views, prefix=prefix, stage=stage, rows=body_rows)
        if body_rows and uses_dspark_swa_indices(draft, runtime.parallel.cp) else None
    )
    if indices is not None:
        items.append(indices)
    global_tokens = sum(v.q_len for v in global_proposals)
    body, previous = frontend.body_logical(
        draft_model, selected_runtime, _swa_body_views(draft, proposal_views), prefix=prefix,
        ready=body_ready, tokens=body_rows, mode="draft", stages=(stage,) * draft_model.layers,
        global_tokens=max(global_tokens, body_rows), replica=replica, machine=machine,
        hc_collapse_before_sp_gather=hc_collapse_before,
        draft_attention_indices=indices.op_id if indices is not None else "",
    )
    items.extend(body)
    per_req_ks = tuple(_req_k(v) for v in active)
    did_early_hc_collapse = bool(
        hc_collapse_before and any(item.op_id == prefix + "sp_output_gather" for item in body)
    )
    previous = _append_dspark_decode_head(
        items, frontend, model, draft, draft_model, draft_model, runtime, selected_runtime, proposal_views, previous,
        prefix=prefix, stage=stage, requests=requests, body_input_rows=body_rows, k_steps=k_steps,
        spec_method=spec_method, hc_collapsed=did_early_hc_collapse, base_rows_override=sum(per_req_ks),
        per_req_ks=per_req_ks, sample_proposals=assembly != "model" or not dflash,
    )
    region = _build_draft_region(
        items, proposal_views, selected_runtime, draft_model.activation_dtype, q_phys, selections,
        replay_scope=eff_scope,
    )
    return [region], previous, ((0, previous) if q_valid else None)


def _restore_draft_pcp_hidden(
    frontend: _SpeculationLogicalFrontend, items: list[LogicalOpNode], previous: str, *, step_model: ModelSpec,
    selected_runtime: Software, proposal_views: Sequence[RequestView], rows: int, prefix: str,
    stage: int, requests: tuple[str, ...], phase_name: str,
) -> tuple[str, int, bool]:
    """Gather and unpermute PCP-sharded draft prefill hidden states before bootstrap logits."""
    from mindie_agent.sim.prediction.frontend.body import _resolve_hc_final_collapse

    per_peer_rows, restored_rows = pcp_uniform_peer_rows(proposal_views, selected_runtime.parallel.pcp, local_rows=rows)
    if restored_rows <= 0:
        return previous, rows, False
    pcp_normalized = selected_runtime.final_norm_scope == "all"
    if pcp_normalized:
        finals, previous = frontend.final_mixer_logical(
            step_model, previous, prefix=prefix, mode=phase_name, stage=stage, tokens=rows, requests=requests,
        )
        items.extend(finals)
    hc_mult, collapse_mode = _resolve_hc_final_collapse(step_model)
    has_lowrank = any(plan.hc_lowrank > 0 for plan in step_model.layer_plans)
    gather_hidden = (
        hc_mult * step_model.hidden_size
        if not pcp_normalized and hc_mult > 1 and (has_lowrank or collapse_mode != "none")
        else step_model.hidden_size
    )
    restore_nodes, previous = emit_pcp_hidden_gather_restore_logical(
        prefix=prefix.rstrip("."), gather_name="pcp_hidden_gather", restore_name="pcp_hidden_restore",
        stage=stage, layer=-1, requests=requests, mode=phase_name, dep=previous,
        local_rows=rows, global_rows=restored_rows, hidden=gather_hidden,
        pcp=int(selected_runtime.parallel.pcp), act_dtype=step_model.activation_dtype,
        runtime=selected_runtime, source=evidence.SOURCE_SPEC_DECODE_MTP_PROPOSER.reference,
        per_peer_rows=per_peer_rows,
    )
    items.extend(restore_nodes)
    return previous, restored_rows, pcp_normalized


def _append_prefill_bootstrap(
    regions: list[LogicalDraftRegion], items: list[LogicalOpNode], previous: str, *, frontend: _SpeculationLogicalFrontend,
    model: ModelSpec, draft: DraftSpec, step_model: ModelSpec, draft_model: ModelSpec,
    plans: Sequence[LayerPlan], runtime: Software, selected_runtime: Software,
    proposal_views: Sequence[RequestView], selected: Sequence[RequestView], all_active: Sequence[RequestView],
    rows: int, prefix: str, stage: int, replica: int, machine: Hardware | None,
    selections: _ImplementationSelections, module_index: Slot[int], bootstrap_k: int, eff_scope: str,
    replay_scope: str, external_context: bool, draft_cap: int, widths: Mapping[str, int],
    cyclic: bool = False, multi_module: bool = False, body_input_rows: int | None = None,
    normalized: bool = False,
) -> tuple[str, tuple[int, str] | None]:
    """Seed all K >= 1 initial step-1 proposals on a final prompt chunk (samples=True)."""
    def _wants_bootstrap(view: RequestView) -> bool:
        return bool(view.samples) and (
            int(widths[str(view.request_id)] or 0) > 0 if str(view.request_id) in widths else True
        )

    sampled_local = tuple(v for v in selected if _wants_bootstrap(v))
    sampled_global = tuple(v for v in all_active if _wants_bootstrap(v))
    if bootstrap_k < 1 or not sampled_global:
        return previous, None
    last_active = None
    if sampled_local:
        sampled_ids = {v.request_id for v in sampled_local}
        head_views = tuple(replace(pv, samples=(pv.request_id in sampled_ids)) for pv in proposal_views)
        previous = _append_ar_decode_head(
            items, frontend, model, draft, step_model, draft_model, selected_runtime, head_views, previous,
            prefix=prefix, stage=stage,
            body_input_rows=rows if body_input_rows is None else body_input_rows,
            phase="draft_prefill", normalized=normalized,
        )
        regions[-1] = _build_draft_region(
            items, proposal_views, selected_runtime, draft_model.activation_dtype, rows, selections,
            replay_scope=eff_scope, module_index=module_index,
        )
        last_active = (len(regions) - 1, previous)

    def _boot_decode_views(views: tuple[RequestView, ...], b_step: int) -> tuple[RequestView, ...]:
        return tuple(
            replace(
                v, q_len=1,
                context=(
                    min(v.context + v.q_len + (b_step - 1), max(0, draft_cap - 1))
                    if draft_cap > 0 else v.context + v.q_len + (b_step - 1)
                ),
                samples=True, phase="decode", draft_verify=False, draft_proposal_tokens=0,
            )
            for v in views
        )

    for b_step in range(1, bootstrap_k):
        b_views = _boot_decode_views(sampled_local, b_step)
        b_global_views = _boot_decode_views(sampled_global, b_step)
        b_rows, b_global = len(b_views), len(b_global_views)
        b_runtime, b_selections, b_scope = _draft_step_runtime(
            runtime, draft, b_views, b_global_views, b_rows, replay_scope=replay_scope,
            external_context=external_context, draft_model=draft_model, keep_draft_sp=False,
            step=b_step, decode_query_len=1,
        )
        b_step_model = _cyclic_draft_model(draft_model, plans, b_step) if (cyclic or multi_module) else draft_model
        b_prefix = f"draft_prefill_step{b_step}."
        b_reqs = tuple(v.request_id for v in b_views)
        if draft.kind == "eagle3":
            b_items: list[LogicalOpNode] = []
            body_ready = _last_ready(previous)
        else:
            b_feat_nodes, proj_id = build_draft_features_logical(
                model, draft, draft_model, b_step_model, b_runtime, previous=previous, prefix=b_prefix,
                stage=stage, requests=b_reqs, rows=b_rows, feature_rows=b_rows,
                tp=int(b_runtime.parallel.tp), phase="draft",
            )
            b_items = list(b_feat_nodes)
            body_ready = proj_id if b_rows else _last_ready(previous)
        b_raw, previous = frontend.body_logical(
            b_step_model, b_runtime, b_views, prefix=b_prefix, ready=body_ready, tokens=b_rows, mode="draft",
            stages=(stage,) * b_step_model.layers, global_tokens=b_global, replica=replica, machine=machine,
        )
        b_items.extend(b_raw)
        if b_rows:
            previous = _append_ar_decode_head(
                b_items, frontend, model, draft, b_step_model, draft_model, b_runtime, b_views, previous,
                prefix=b_prefix, stage=stage, body_input_rows=b_rows, phase="draft",
            )
        regions.append(_build_draft_region(
            b_items, b_views, b_runtime, draft_model.activation_dtype, b_rows, b_selections,
            replay_scope=b_scope, step=b_step, module_index=module_index,
        ))
        if b_rows:
            last_active = (len(regions) - 1, previous)
    return previous, last_active


def build_fused_eh_norm_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, requests: tuple[str, ...],
    rows: int, hidden_size: int, dtype: str, phase: str,
) -> tuple[LogicalOpNode, ...]:
    """Build single fused Triton ``_fused_eh_norm_kernel`` as a pure SSA ``LogicalOpNode``."""
    act_code = parse_dtype_code(dtype)
    concat_width = _DUAL_STREAM_FACTOR * hidden_size
    row_shape, out_shape, weight_shape, pos_shape = (rows, hidden_size), (rows, concat_width), (hidden_size,), (rows,)
    builder = LogicalGraphBuilder(prefix="", layer_idx=-1, role=_logical_role(phase), stage=stage, requests=requests)
    pos_in = builder.input("pos_ptr", pos_shape, DTypeCode.INT32)
    embeds_in = builder.input("embeds_ptr", row_shape, act_code, producer=NodeId(deps[0]) if deps else None)
    prev_in = builder.input(
        "prev_ptr", row_shape, act_code,
        producer=NodeId(deps[-1]) if len(deps) >= _MTP_SP_RESIDUAL_DEPS else None,
    )
    enorm_w = builder.input("enorm_w_ptr", weight_shape, act_code)
    hnorm_w = builder.input("hnorm_w_ptr", weight_shape, act_code)
    terms = (
        vector_cast("embeds32", "embeds_ptr", row_shape, act_code, DTypeCode.FP32),
        vector_cast("prev32", "prev_ptr", row_shape, act_code, DTypeCode.FP32),
        vector_cast("enorm_w32", "enorm_w_ptr", weight_shape, act_code, DTypeCode.FP32),
        vector_cast("hnorm_w32", "hnorm_w_ptr", weight_shape, act_code, DTypeCode.FP32),
        VectorTermBinding("pos_zero", "compare", "eq", ("pos_ptr", 0), pos_shape, DTypeCode.INT32, result_dtype=Slot.of(DTypeCode.BOOL)),
        VectorTermBinding("pos_mask", "broadcast", "expand", ("pos_zero",), row_shape, DTypeCode.BOOL),
        VectorTermBinding("embeds_masked", "select", "where", ("pos_mask", 0.0, "embeds32"), row_shape, DTypeCode.FP32),
        *rms_terms("enorm", "embeds_masked", "enorm_w32", row_shape, _DEFAULT_NORM_EPS),
        *rms_terms("hnorm", "prev32", "hnorm_w32", row_shape, _DEFAULT_NORM_EPS),
        vector_cast("enorm_out", "enorm", row_shape, DTypeCode.FP32, act_code),
        vector_cast("hnorm_out", "hnorm", row_shape, DTypeCode.FP32, act_code),
        VectorTermBinding("out_ptr", "indexed_move", "pad", ("enorm_out", "hnorm_out"), row_shape, act_code, result_shape=Slot.of(out_shape)),
    )
    builder.vector_ssa(
        terms,
        ((PortName("pos_ptr"), pos_in), (PortName("embeds_ptr"), embeds_in), (PortName("prev_ptr"), prev_in),
         (PortName("enorm_w_ptr"), enorm_w), (PortName("hnorm_w_ptr"), hnorm_w)),
        output_bindings=((PortName("out_ptr"), PortName("out_ptr")),),
        independent_rows=rows, name=op_id, family=OpFamilyId("rmsnorm"),
    )
    (raw_node,) = builder.emit_logical_nodes()
    out_layout = TensorLayoutDeclaration(shape=Slot.of(out_shape), storage_shape=Slot.of(out_shape))
    ports = replace(raw_node.ports, output_layout=Slot.of(out_layout))
    native_call = NativeCallDeclaration(
        abi_id=Slot.of(_FUSED_EH_NORM_KERNEL), caller=Slot.of(_FUSED_EH_NORM_CALLER),
        source=Slot.of(_FUSED_EH_NORM_SOURCE), inputs=ports.tensor_inputs, outputs=ports.tensor_outputs,
        native_kinds=(_FUSED_EH_NORM_KERNEL,),
    )
    symbol = SymbolName(_FUSED_EH_NORM_KERNEL)
    return (replace(
        raw_node, data_deps=deps, ports=ports,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(symbol), implementation=Slot.of(_FUSED_EH_NORM_KERNEL),
                native_kinds=(symbol,), native_source=Slot.of(_FUSED_EH_NORM_SOURCE),
                native_call=Slot.of(native_call), native_implementation=Slot.of(native_call),
            ),
            pointwise=OpPointwiseContract(
                hidden_size=Slot.of(concat_width), reduction_width=Slot.of(concat_width),
                norm_has_weight=Slot.of(True), norm_has_bias=Slot.of(False),
            ),
        ),
    ),)


def _draft_model_quant(model: ModelSpec, draft: DraftSpec, *, external_context: bool) -> QuantSpec:
    """Resolve draft model quantization using orthogonal structural traits."""
    resolved = draft_quant(model, draft)
    if (
        external_context or draft.kind != "mtp" or draft.input_mode != "normalized_concat"
        or draft.input_projection_category != "linear_param_bf16" or not model.quant.present
        or not draft.weight_category
    ):
        return resolved
    target = model.quant.value
    if target.weight_format in FLOAT_WEIGHT_FORMATS and target.expert_weight_format in FLOAT_WEIGHT_FORMATS:
        return resolved
    exclusions = tuple(item for item in target.exclusions if item != draft.weight_category)
    return replace(target, exclusions=exclusions, kv_dtype=resolved.kv_dtype, layer_quant_overrides=())


def _keep_ar_draft_sp(draft: DraftSpec, runtime: Software, *, rows: int, prefill: bool) -> bool:
    """True when normalized-concat MoE MTP executes under target sequence parallelism."""
    if (
        prefill or rows <= 0 or draft.kind != "mtp" or draft.input_mode != "normalized_concat"
        or draft.num_experts <= 0
    ):
        return False
    parallel = runtime.parallel
    if (
        parallel.tp <= 1 or parallel.pp != 1 or parallel.ep < parallel.tp
        or parallel.ep % parallel.tp != 0 or "sequence_parallel" not in runtime.kernels
    ):
        return False
    decl = runtime.kernels["sequence_parallel"]
    if not isinstance(decl, Mapping):
        return False
    if (str(decl["sp_scope"]) if "sp_scope" in decl else "stage_entry_all_layers") != "stage_entry_all_layers":
        return False
    sp_padding = str(decl["padding"]) if "padding" in decl else "none"
    return sp_padding == "right_to_tp" or (rows % parallel.tp == 0)


def _merge_rewired_gather_ports(
    bridged_ports: OpPortContract, rewired_ports: OpPortContract, *, shape: tuple[int, int],
) -> OpPortContract:
    """Overlay non-shape rewired SP gather metadata onto SSA-derived collective ports."""
    out_layout = TensorLayoutDeclaration(shape=Slot.of(shape), storage_shape=Slot.of(shape))
    return replace(
        bridged_ports,
        control_edges=rewired_ports.control_edges if rewired_ports.control_edges.present else bridged_ports.control_edges,
        materialized=rewired_ports.materialized if rewired_ports.materialized.present else bridged_ports.materialized,
        component_exit=rewired_ports.component_exit if rewired_ports.component_exit.present else bridged_ports.component_exit,
        published_call_output=(
            rewired_ports.published_call_output if rewired_ports.published_call_output.present else bridged_ports.published_call_output
        ),
        materialization=rewired_ports.materialization if rewired_ports.materialization.present else bridged_ports.materialization,
        materialization_reason=(
            rewired_ports.materialization_reason if rewired_ports.materialization_reason.present else bridged_ports.materialization_reason
        ),
        output_layout=Slot.of(out_layout),
    )


def _match_mtp_sp_exit_tail_logical(
    body_nodes: Sequence[LogicalOpNode], previous: str, *, rows: int, hidden_size: int,
) -> tuple[list[LogicalOpNode], LogicalOpNode, LogicalOpNode, LogicalOpNode | None, int, int] | None:
    """Validate and pop the trailing SP residual + allgather (+ optional view trim) motif on SSA nodes."""
    nodes = list(body_nodes)
    if not nodes:
        return None
    trim_node: LogicalOpNode | None = None
    if nodes[-1].op_id == previous and nodes[-1].semantic_kind == "tensor_view" and len(nodes[-1].data_deps) == 1:
        trim_node = nodes.pop()
    if len(nodes) < _MTP_SP_RESIDUAL_DEPS:
        return None
    gather_node = nodes[-1]
    if (
        gather_node.semantic_kind != "allgather" or not gather_node.sharding.sequence_parallel.present
        or len(gather_node.data_deps) != 1
        or (trim_node is not None and trim_node.data_deps[0] != gather_node.op_id)
        or (trim_node is None and gather_node.op_id != previous)
    ):
        return None
    residual_node = nodes[-_MTP_SP_RESIDUAL_DEPS]
    if (
        residual_node.op_id != gather_node.data_deps[0]
        or residual_node.semantic_kind not in {"add", "elementwise"}
        or len(residual_node.data_deps) != _MTP_SP_RESIDUAL_DEPS
        or residual_node.execution.lowering.structure_block != Slot.of("ffn")
        or residual_node.execution.lowering.structure_role != Slot.of("residual")
    ):
        return None
    in_shape = (
        gather_node.logical_inputs[0].shape
        if gather_node.logical_inputs and gather_node.logical_inputs[0].shape
        else gather_node.ports.tensor_inputs[0].shape.value_or(())
        if gather_node.ports.tensor_inputs else node_primary_shape(residual_node)
    )
    out_shape = node_primary_shape(gather_node)
    if len(in_shape) != _MTP_SP_RESIDUAL_DEPS or len(out_shape) != _MTP_SP_RESIDUAL_DEPS:
        return None
    local_rows, in_width = in_shape
    global_rows, out_width = out_shape
    if (
        in_width != hidden_size or out_width != hidden_size or local_rows <= 0 or global_rows <= 0
        or global_rows % local_rows != 0 or rows <= 0 or rows > global_rows
    ):
        return None
    del nodes[-_MTP_SP_RESIDUAL_DEPS:]
    return nodes, residual_node, gather_node, trim_node, local_rows, global_rows


def _build_mtp_sp_exit_logical(
    *, residual_node: LogicalOpNode, gather_node: LogicalOpNode, trim_node: LogicalOpNode | None,
    prefix: str, stage: int, requests: tuple[str, ...], rows: int, local_rows: int,
    global_rows: int, hidden_size: int, dtype: str, phase: str,
) -> tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]:
    """Emit pure SSA ``ConcatD -> AllGather(2H) -> affine Slice x2 -> AddRmsNormBias`` nodes."""
    ffn_out_id, residual_src_id = residual_node.data_deps
    binding_by_prod = {b.producer.value: b.port for b in residual_node.ports.input_bindings.value_or(())}
    ffn_port = binding_by_prod[ffn_out_id] if ffn_out_id in binding_by_prod else PortName("output")
    res_port = binding_by_prod[residual_src_id] if residual_src_id in binding_by_prod else PortName("output")
    act_code = parse_dtype_code(dtype)
    concat_width = _DUAL_STREAM_FACTOR * hidden_size
    local_half, local_concat = (local_rows, hidden_size), (local_rows, concat_width)
    global_concat, norm_shape = (global_rows, concat_width), (rows, hidden_size)
    builder = LogicalGraphBuilder(prefix="", layer_idx=-1, role=_logical_role(phase), stage=stage, requests=requests)
    ffn_in = builder.input("x", local_half, act_code, producer=NodeId(ffn_out_id), port=ffn_port)
    res_in = builder.input("z", local_half, act_code, producer=NodeId(residual_src_id), port=res_port)
    concat_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.Cat), source=Slot.of(_MTP_SP_CLOSE_SOURCE),
        inputs=(
            TensorGeometry(PortName("x"), dtype=Slot.of(act_code), shape=Slot.of(local_half), producer=Slot.of(NodeId(ffn_out_id))),
            TensorGeometry(PortName("z"), dtype=Slot.of(act_code), shape=Slot.of(local_half), producer=Slot.of(NodeId(residual_src_id))),
        ),
        outputs=(TensorGeometry(PortName("y"), dtype=Slot.of(act_code), shape=Slot.of(local_concat)),),
        native_kinds=("ConcatD",),
    )
    concat_val = builder.vector_ssa(
        (VectorTermBinding("y", "indexed_move", "pad", ("x", "z"), local_half, act_code, result_shape=Slot.of(local_concat)),),
        ((PortName("x"), ffn_in), (PortName("z"), res_in)),
        output_bindings=((PortName("y"), PortName("y")),),
        independent_rows=local_rows, name=prefix + "sp_residual_concat",
        family=OpFamilyId("tensor_materialization"), native_call=Slot.of(concat_call),
    )
    gathered_val = builder.collective(
        concat_val, kind="allgather", axis=_gather_mesh_axis(gather_node),
        group_size=global_rows // local_rows, dim=0, name=gather_node.op_id,
    )
    split_src = (
        builder.narrow(gathered_val, axis=0, start=0, length=rows)
        if trim_node is not None or rows < global_rows else gathered_val
    )
    hidden_view = builder.narrow(split_src, axis=1, start=0, length=hidden_size, shared_temporary=prefix + "sp_hidden_split")
    residual_view = builder.narrow(split_src, axis=1, start=hidden_size, length=hidden_size, shared_temporary=prefix + "sp_residual_split")
    builder.norm(
        hidden_view, kind="add_rmsnorm_bias", residual=residual_view, eps=Slot.of(_DEFAULT_NORM_EPS),
        gamma_offset=0.0, has_weight=True, has_norm_bias=False, name=prefix + "final_norm",
    )
    raw_concat, raw_gather, raw_final_norm = builder.emit_logical_nodes()
    concat_layout = TensorLayoutDeclaration(shape=Slot.of(local_concat), storage_shape=Slot.of(local_concat))
    concat_node = replace(raw_concat, ports=replace(raw_concat.ports, output_layout=Slot.of(concat_layout)))
    rewired_gather = rewire_port_contract(gather_node.ports, {NodeId(residual_node.op_id): NodeId(concat_node.op_id)})
    gathered_node = replace(
        raw_gather, layer_idx=gather_node.layer_idx,
        ports=_merge_rewired_gather_ports(raw_gather.ports, rewired_gather, shape=global_concat),
        sharding=gather_node.sharding, execution=gather_node.execution,
        stream=gather_node.stream, capture=gather_node.capture,
    )
    slice_realizations = tuple(replace(r, intent="slice") for r in raw_final_norm.ports.affine_realizations)
    norm_layout = TensorLayoutDeclaration(shape=Slot.of(norm_shape), storage_shape=Slot.of(norm_shape))
    rstd_layout = TensorLayoutDeclaration(shape=Slot.of((rows,)), storage_shape=Slot.of((rows,)))
    norm_outputs = (
        TensorGeometry(PortName("norm"), dtype=Slot.of(act_code), shape=Slot.of(norm_shape), layout=Slot.of(norm_layout)),
        TensorGeometry(PortName("residual"), dtype=Slot.of(act_code), shape=Slot.of(norm_shape), layout=Slot.of(norm_layout)),
        TensorGeometry(PortName("rstd"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of((rows,)), layout=Slot.of(rstd_layout)),
    )
    final_controls = raw_final_norm.ports.control_edges
    if trim_node is not None:
        rewired_trim = rewire_port_contract(trim_node.ports, {NodeId(gather_node.op_id): NodeId(gathered_node.op_id)})
        if rewired_trim.control_edges.present:
            final_controls = Slot.of(tuple(dict.fromkeys((*rewired_trim.control_edges.value, *final_controls.value_or(())), True)))
    norm_bytes = round(rows * hidden_size * dtype_bytes(act_code.value))
    final_norm_node = replace(
        raw_final_norm,
        logical_outputs=(
            TensorSpec("norm", norm_shape, act_code, norm_bytes),
            TensorSpec("residual", norm_shape, act_code, norm_bytes),
            TensorSpec("rstd", (rows,), DTypeCode.FP32, rows * _DRAFT_FP32_BYTES),
        ),
        control_deps=tuple(edge.predecessor.value for edge in final_controls.value_or(())),
        ports=replace(
            raw_final_norm.ports, control_edges=final_controls, primary_output=Slot.of(PortName("norm")),
            output_layout=Slot.of(norm_layout), tensor_outputs=norm_outputs, affine_realizations=slice_realizations,
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName(_ADD_RMS_NORM_BIAS_KIND)),
                api=Slot.of(_ADD_RMS_NORM_BIAS_KIND), native_source=Slot.of(_MTP_SP_CLOSE_SOURCE),
            ),
            pointwise=OpPointwiseContract(
                hidden_size=Slot.of(hidden_size), reduction_width=Slot.of(hidden_size),
                norm_has_weight=Slot.of(True), norm_has_bias=Slot.of(False),
            ),
        ),
    )
    return concat_node, gathered_node, final_norm_node


def rewrite_mtp_sp_exit_logical(
    body_nodes: Sequence[LogicalOpNode], previous: str, *, prefix: str, stage: int,
    requests: tuple[str, ...], rows: int, hidden_size: int, dtype: str, phase: str,
) -> tuple[tuple[LogicalOpNode, ...], str, bool]:
    """Rewrite SP MTP tail via pure SSA ``ConcatD -> sp_all_gather(2H) -> affine Slice x2 -> AddRmsNormBias``."""
    matched = _match_mtp_sp_exit_tail_logical(body_nodes, previous, rows=rows, hidden_size=hidden_size)
    if matched is None:
        return tuple(body_nodes), previous, False
    prefix_nodes, residual_node, gather_node, trim_node, local_rows, global_rows = matched
    concat_node, gathered_node, final_norm_node = _build_mtp_sp_exit_logical(
        residual_node=residual_node, gather_node=gather_node, trim_node=trim_node,
        prefix=prefix, stage=stage, requests=requests, rows=rows, local_rows=local_rows,
        global_rows=global_rows, hidden_size=hidden_size, dtype=dtype, phase=phase,
    )
    return (*prefix_nodes, concat_node, gathered_node, final_norm_node), final_norm_node.op_id, True


def _build_draft_model(
    model: ModelSpec, draft: DraftSpec, plans: Sequence[LayerPlan], runtime: Software,
    machine: Hardware | None, *, external_context: bool,
) -> tuple[ModelSpec, bool]:
    draft_model = replace(
        model, name="draft", layers=draft.layers, hidden_size=draft.hidden_size,
        num_heads=draft.num_heads, num_kv_heads=draft.num_kv_heads, head_dim=draft.head_dim,
        intermediate_size=draft.intermediate_size, layer_plans=LayerSequence.from_layers(plans), auxiliary=EMPTY_SLOT,
        expert_routing=(), num_experts=draft.num_experts, top_k=draft.top_k,
        vocab_size=draft.vocab_size or model.vocab_size,
        quant=Slot.of(_draft_model_quant(model, draft, external_context=external_context)),
        activation_dtype=draft.activation_dtype, compute_dtype=draft.activation_dtype,
    )
    if external_context:
        return _draft_cache_model(model, draft, draft_model, runtime, machine)
    return draft_model, True


def _resolve_ar_module_strategy(
    draft: DraftSpec, plans: Sequence[LayerPlan], n_predict_meta: int, *, steps: int, configured_k: int,
) -> tuple[bool, bool]:
    """Determine structural cyclic_nextn / multi_module_mtp mode and validate configured K."""
    cyclic = bool(draft.execution_mode == "cyclic_nextn" and len(plans) > 1)
    multi_module = bool(
        not cyclic and draft.kind == "mtp" and len(plans) > 1 and (
            draft.execution_mode == "multi_module_mtp"
            or n_predict_meta > 1
            or min(int(draft.layers), max(configured_k, steps)) > 1
        )
    )
    if multi_module:
        module_count = len(plans)
        n_predict = n_predict_meta or (module_count if draft.execution_mode == "multi_module_mtp" else 0)
        check_k = configured_k if configured_k > 0 else steps
        if check_k > 0 and module_count > 1 and check_k % module_count != 0:
            raise ModelingError(f"multi_module_mtp_non_divisible_n_predict:k={check_k}:n_predict={module_count}")
        if n_predict > 0 and check_k > 0 and check_k % n_predict != 0:
            raise ModelingError(f"multi_module_mtp_non_divisible_n_predict:k={check_k}:n_predict={n_predict}")
    return cyclic, multi_module


def _lower_ar_draft_steps(
    frontend: _SpeculationLogicalFrontend, model: ModelSpec, draft: DraftSpec, draft_model: ModelSpec,
    plans: Sequence[LayerPlan], runtime: Software, active: Sequence[RequestView],
    all_active: Sequence[RequestView], ready: str | Sequence[str], *, prefill: bool,
    external_context: bool, replica: int, replay_scope: str, machine: Hardware | None,
    assembly: str, widths: Mapping[str, int],
    contract: _draft_spec_mod.SpeculativeExecutionContract | None = None,
    physical_rank: int | None = None,
) -> _LogicalDraftProgramResult:
    """[Cohesive-Pipeline] Lower serial MTP/EAGLE/EAGLE3 draft steps (including prefill bootstrap and multi-module MTP)."""
    if prefill:
        steps = 1
    elif contract is not None:
        sched_views = tuple(
            replace(
                v,
                next_draft_proposal_tokens=(
                    Slot.of(int(widths[str(v.request_id)])) if str(v.request_id) in widths else v.next_draft_proposal_tokens
                ),
            )
            for v in all_active
        )
        steps = contract.build_step_schedule(sched_views).num_steps
    else:
        steps = max((int(widths.get(str(v.request_id), 0) or v.draft_proposal_tokens) for v in all_active), default=1)
    configured_k = _configured_draft_proposal_tokens(runtime) or steps
    if not prefill and steps > 0:
        _draft_spec_mod.validate_fia_speculative_tokens(steps)
    cyclic, multi_module = _resolve_ar_module_strategy(
        draft, plans, runtime.speculative_input.multi_module_mtp_n_predict, steps=steps, configured_k=configured_k,
    )
    regions: list[LogicalDraftRegion] = []
    previous: str | Sequence[str] = ready
    stage, tp = runtime.parallel.pp - 1, runtime.parallel.tp
    share_selection = bool(
        (draft.index_share_for_mtp_iteration or any(plan.index_share_for_mtp_iteration for plan in plans))
        and not prefill and draft.attention_kind in {"mla", "gqa"}
    )
    mtp_topks: dict[int, str] = {}
    draft_cap = _effective_draft_context_cap(draft, runtime)
    last_active = None
    per_request_steps = not prefill and draft.kind == "eagle3"

    def participates(view: RequestView, step: int) -> bool:
        width = widths.get(str(view.request_id))
        return (view.draft_proposal_tokens if width is None else width) > step

    for step in range(steps):
        selected = tuple(v for v in active if participates(v, step)) if per_request_steps else active
        global_selected = tuple(v for v in all_active if participates(v, step)) if per_request_steps else all_active
        proposal_views = tuple(
            _proposal_view(v, prefill=prefill, serial=not prefill, step=step, draft_cap=draft_cap, multi_module=multi_module)
            for v in selected
        )
        global_proposals = tuple(
            _proposal_view(v, prefill=prefill, serial=not prefill, step=step, draft_cap=draft_cap, multi_module=multi_module)
            for v in global_selected
        )
        active_rows = rows = sum(v.q_len for v in proposal_views)
        if (
            draft.attention_kind == "gqa" and runtime.parallel.cp == 1 and not prefill
            and replay_scope == "full" and not _draft_enforce_eager(runtime) and rows
        ):
            request_sizes = runtime.decode_cudagraph_capture_request_sizes
            if step and request_sizes and not multi_module:
                rows = min((size for size in request_sizes if size >= rows), default=rows)
            else:
                rows = _draft_capture_bucket(runtime, rows) or rows
        decode_q_len = max((v.q_len for v in proposal_views), default=1)
        keep_draft_sp = _keep_ar_draft_sp(draft, runtime, rows=rows, prefill=prefill)
        selected_runtime, selections, eff_scope = _draft_step_runtime(
            runtime, draft, proposal_views, global_proposals, rows, replay_scope=replay_scope,
            external_context=external_context, draft_model=draft_model, keep_draft_sp=keep_draft_sp,
            step=step, decode_query_len=decode_q_len,
        )
        step_model = _cyclic_draft_model(draft_model, plans, step) if (cyclic or multi_module) else draft_model
        pcp_prefill = bool(prefill and selected_runtime.parallel.pcp > 1)
        if pcp_prefill:
            from mindie_agent.sim.prediction.execution.rank_ledger import selected_lane
            lane = selected_lane(selected_runtime.parallel, machine, replica, physical_rank)
            proposal_views, rows, _ = frontend.partition_views(
                proposal_views, selected_runtime, rows, model=step_model, lane=lane,
            )
        requests = tuple(v.request_id for v in proposal_views)
        prefix = "draft_prefill." if prefill else f"draft{step}."
        phase_name = "draft_prefill" if prefill else "draft"
        items: list[LogicalOpNode] = []
        body_ready = previous
        if not prefill and active_rows:
            emb_nodes, body_ready = build_draft_embedding_logical(
                draft, previous=body_ready, prefix=prefix, stage=stage,
                requests=requests, rows=rows, tp=1, phase=phase_name,
            )
            items.extend(emb_nodes)
        if draft.kind != "eagle3" or prefill or step == 0:
            feat_nodes, proj_id = build_draft_features_logical(
                model, draft, draft_model, step_model, runtime, previous=body_ready, prefix=prefix,
                stage=stage, requests=requests, rows=rows, feature_rows=rows, tp=tp, phase=phase_name,
            )
            items.extend(feat_nodes)
            body_ready = proj_id if rows else _last_ready(body_ready)
        global_tokens = sum(v.q_len for v in global_proposals)
        if pcp_prefill:
            cohort_tokens = frontend.pcp_cohort_tokens(
                global_proposals, proposal_views, rows, selected_runtime,
                global_tokens=global_tokens, global_views=global_proposals,
            )
            assert cohort_tokens is not None
            global_tokens = cohort_tokens
        can_reuse_topk = bool(
            share_selection and not prefill and step > 0
            and all(p.index in mtp_topks for p in step_model.layer_plans if p.indexer)
        )
        body_step_model = step_model
        shared_kpool_layers = tuple(
            p.index for p in step_model.layer_plans
            if can_reuse_topk and p.owns_index_k and p.index_kpool_compress and p.index_share_for_mtp_iteration
        )
        carry_nodes: tuple[LogicalOpNode, ...] = ()
        if shared_kpool_layers:
            body_step_model = replace(
                step_model,
                layer_plans=LayerSequence.from_layers(
                    replace(p, owns_index_k=False) if p.index in shared_kpool_layers else p
                    for p in step_model.layer_plans
                ),
            )
            carry_nodes = build_keypool_state_carry_logical(
                draft, carry_dep=_last_ready(body_ready), prefix=prefix, stage=stage,
                shared_kpool_layers=shared_kpool_layers, requests=requests, phase=phase_name,
            )
            items.extend(carry_nodes)
        body_seq, previous = frontend.body_logical(
            body_step_model, selected_runtime, proposal_views, prefix=prefix, ready=_last_ready(body_ready),
            tokens=rows, mode=phase_name, stages=(stage,) * body_step_model.layers,
            global_tokens=max(global_tokens, rows), replica=replica, machine=machine,
            topk_scope=mtp_topks if (share_selection and not prefill) else None, reuse_index_selection=can_reuse_topk,
        )
        body_list = list(body_seq)
        if carry_nodes:
            body_list = list(wire_keypool_state_carry_logical(body_list, carry_nodes))
        mtp_sp_normalized = False
        if keep_draft_sp and not prefill and rows:
            rewritten, previous, mtp_sp_normalized = rewrite_mtp_sp_exit_logical(
                body_list, previous, prefix=prefix, stage=stage, requests=requests, rows=rows,
                hidden_size=draft.hidden_size, dtype=draft.activation_dtype, phase=phase_name,
            )
            body_list = list(rewritten)
        items.extend(body_list)
        body_output_rows, pcp_normalized = rows, False
        if pcp_prefill:
            previous, body_output_rows, pcp_normalized = _restore_draft_pcp_hidden(
                frontend, items, previous, step_model=step_model, selected_runtime=selected_runtime,
                proposal_views=proposal_views, rows=rows, prefix=prefix, stage=stage,
                requests=requests, phase_name=phase_name,
            )
        module_index = Slot.of(step % len(plans)) if multi_module else EMPTY_SLOT
        if prefill:
            regions.append(_build_draft_region(
                items, proposal_views, selected_runtime, draft_model.activation_dtype, rows, selections,
                replay_scope=eff_scope, module_index=module_index,
            ))
            if assembly == "service":
                bootstrap_k = max(
                    (int(widths.get(str(v.request_id), 0) or 0) for v in all_active if v.samples),
                    default=_configured_draft_proposal_tokens(runtime),
                )
                if bootstrap_k > 0:
                    previous, last_active = _append_prefill_bootstrap(
                        regions, items, previous, frontend=frontend, model=model, draft=draft,
                        step_model=step_model, draft_model=draft_model, plans=plans, runtime=runtime,
                        selected_runtime=selected_runtime, proposal_views=proposal_views,
                        selected=selected, all_active=all_active, rows=rows, prefix=prefix,
                        stage=stage, replica=replica, machine=machine,
                        selections=selections, module_index=module_index, bootstrap_k=bootstrap_k,
                        eff_scope=eff_scope, replay_scope=replay_scope, external_context=external_context,
                        draft_cap=draft_cap, widths=widths, cyclic=cyclic, multi_module=multi_module,
                        body_input_rows=body_output_rows, normalized=pcp_normalized,
                    )
            continue
        previous = _append_ar_decode_head(
            items, frontend, model, draft, step_model, draft_model, selected_runtime, proposal_views, previous,
            prefix=prefix, stage=stage, body_input_rows=rows, phase="draft",
            normalized=mtp_sp_normalized,
        )
        regions.append(_build_draft_region(
            items, proposal_views, selected_runtime, draft_model.activation_dtype, rows, selections,
            replay_scope=eff_scope, step=step, module_index=module_index,
        ))
        if rows:
            last_active = (len(regions) - 1, previous)
    return regions, previous, last_active


def _enforce_draft_execution_contracts(
    runtime: Software, draft: DraftSpec, *, spec_method: str, explicit_method: str, max_k: int = 0,
) -> _draft_spec_mod.SpeculativeExecutionContract:
    """Enforce locked simulation synthetic-draft policy and Ascend DCP precedence."""
    spine = runtime.spine_contract.value if runtime.spine_contract.present else None
    raw_mode = (
        runtime.stack_context.optimization_mode
        or (spine.requested_options.optimization_mode if spine is not None else "")
    ).strip().lower()
    if not raw_mode:
        stack_track = (
            runtime.stack_context.stack_track
            or (spine.stack_track if spine is not None else "")
        ).strip().lower()
        raw_mode = "modeling" if stack_track == "target" else "simulation"
    opt_mode: Literal["modeling", "simulation"] = "modeling" if raw_mode == "modeling" else "simulation"
    spec_contract = runtime.speculative_input.speculative_contract
    allow_synth = (
        runtime.speculative_input.allow_synthetic_gqa_draft
        or (spec_contract.present and spec_contract.value.allow_synthetic_gqa)
    )
    is_synth = bool(draft.is_synthetic)
    draft_kind = str(draft.kind or "mtp").strip().lower()
    raw_eff = explicit_method or spec_method or draft_kind
    archetype: _draft_spec_mod.SpeculativeArchetype = (
        "dspark" if _is_dspark_block_draft(draft, raw_eff)
        else "draft_model" if draft_kind == "draft_model"
        else "eagle3" if (raw_eff in {"eagle", "eagle3"} or draft_kind in {"eagle", "eagle3"})
        else "mtp"
    )
    use_synth_opt_in = bool(is_synth and opt_mode == "modeling" and allow_synth)
    if use_synth_opt_in:
        eff_method = "eagle3"
    elif (
        explicit_method and explicit_method in _draft_spec_mod.SUPPORTED_SPECULATIVE_METHODS
        and explicit_method not in {"none", "ngram", "ngram_gpu"}
    ):
        eff_method = explicit_method
    elif archetype == "dspark":
        eff_method = "dspark"
    elif draft_kind in {"eagle", "eagle3", "draft_model"}:
        eff_method = draft_kind
    else:
        eff_method = "mtp"
    cfg_k = max(_configured_draft_proposal_tokens(runtime), int(max_k or 0))
    draft_tp = _resolve_draft_tp(runtime, draft)
    provenance: _draft_spec_mod.SpeculativeDraftProvenance = "synthetic_eagle3_gqa" if use_synth_opt_in else "real_checkpoint"
    contract = _draft_spec_mod.SpeculativeExecutionContract(
        archetype=archetype, spec_method=eff_method, num_speculative_tokens=max(1, cfg_k),
        requires_draft_spec=True, draft_tp=draft_tp, optimization_mode=opt_mode,
        allow_synthetic_gqa=use_synth_opt_in, draft_provenance=provenance,
    )
    contract.validate_dcp_spec_gate(Slot.of(draft), runtime.parallel, draft_tp_override=Slot.of(draft_tp))
    return contract


def _append_dspark_decode_head(
    items: list[LogicalOpNode], frontend: _SpeculationLogicalFrontend, model: ModelSpec, draft: DraftSpec,
    step_model: ModelSpec, draft_model: ModelSpec, runtime: Software, selected_runtime: Software,
    proposal_views: Sequence[RequestView], previous: str, *, prefix: str, stage: int,
    requests: tuple[str, ...], body_input_rows: int, k_steps: int, spec_method: str,
    hc_collapsed: bool, phase: str = "draft", base_rows_override: int | None = None,
    per_req_ks: Sequence[int] | None = None, sample_proposals: bool = True,
) -> str:
    req_ks = (
        tuple(int(k) for k in per_req_ks) if per_req_ks is not None
        else (int(k_steps),) * max(1, len(proposal_views))
    )
    logical_q = sum(int(v.q_len) for v in proposal_views)
    wanted_rows = int(base_rows_override) if base_rows_override is not None else sum(req_ks)
    base_rows = min(logical_q, wanted_rows) if logical_q > 0 else 0
    lmhead_pad = _lmhead_tp_pad_rows(runtime, base_rows, max_k=k_steps)
    heads, base_logits_id = frontend.logits_logical(
        step_model, selected_runtime, proposal_views, previous,
        prefix=prefix, mode=phase, stage=stage, sample=False,
        input_tokens=body_input_rows, selected_logit_rows=base_rows,
        vocab_padding_size=ORG_VOCAB_PADDING_SIZE, lmhead_pad_rows=lmhead_pad,
        hc_collapsed=hc_collapsed,
    )
    items.extend(heads)
    if not base_rows or not sample_proposals:
        return base_logits_id
    head_nodes, tail_id = build_dspark_proposal_head_logical(
        model, draft, draft_model, runtime, proposal_views,
        body_ready=previous, logits_ready=base_logits_id, base_rows=base_rows,
        k_steps=k_steps, spec_method=spec_method, prefix=prefix, stage=stage,
        requests=requests, phase=phase, per_req_ks=per_req_ks,
    )
    items.extend(head_nodes)
    return tail_id


def _append_ar_decode_head(
    items: list[LogicalOpNode], frontend: _SpeculationLogicalFrontend, model: ModelSpec, draft: DraftSpec,
    step_model: ModelSpec, draft_model: ModelSpec, selected_runtime: Software,
    proposal_views: Sequence[RequestView], previous: str, *, prefix: str, stage: int,
    body_input_rows: int, phase: str = "draft", normalized: bool = False,
) -> str:
    sampled_views = tuple(v for v in proposal_views if not v.padding and bool(v.samples))
    heads, previous = frontend.logits_logical(
        step_model, selected_runtime, proposal_views, previous,
        prefix=prefix, mode=phase, stage=stage, sample=False,
        input_tokens=body_input_rows, normalized=normalized, selected_logit_rows=len(sampled_views),
    )
    items.extend(heads)
    tail_nodes, previous = build_ar_sample_tail_logical(
        model, draft, draft_model, previous=previous, prefix=prefix, stage=stage,
        sampled_requests=tuple(v.request_id for v in sampled_views),
        selected_rows=len(sampled_views), phase=phase,
    )
    items.extend(tail_nodes)
    return previous


def lower_draft_regions_logical(
    frontend: _SpeculationLogicalFrontend, model: ModelSpec, runtime: Software,
    views: Sequence[RequestView], ready: str | Sequence[str], *,
    global_views: Sequence[RequestView] | None = None, prefill: bool = False,
    replica: int = 0, replay_scope: str = "none", machine: Hardware | None = None,
    assembly: str = "service", next_proposal_widths: Mapping[str, int] | None = None,
    physical_rank: int | None = None,
) -> _LogicalDraftProgramResult:
    """Lower draft regions directly into pure SSA ``LogicalDraftRegion``s."""
    explicit_method = _explicit_spec_method(runtime)
    if explicit_method == "none":
        return [], _last_ready(ready), None
    if explicit_method == "medusa":
        raise ModelingError("unsupported_speculative_method_on_ascend_v2:medusa")
    if explicit_method and not _draft_spec_mod.is_supported_speculative_method(explicit_method, allow_none=True):
        raise ModelingError(f"unsupported_speculative_method:{explicit_method}")
    spec_method = _spec_method(runtime)
    if spec_method in _NON_NEURAL_SPEC_METHODS:
        return [], _last_ready(ready), None
    typed_mode = _declared_draft_mode(runtime).value_or(spec_method or "mtp")
    kind = "dspark" if typed_mode in _DFLASH_SPEC_METHODS else typed_mode
    lookup_draft: Callable[[ModelSpec, str], DraftSpec | None] = optional_draft_spec
    draft = lookup_draft(model, kind)
    if draft is None:
        if explicit_method:
            raise ModelingError(f"neural_speculative_method_requires_draft_spec:{explicit_method}")
        return [], _last_ready(ready), None
    if explicit_method:
        _validate_method_draft_compatibility(explicit_method, draft)
    widths = dict(next_proposal_widths or {})
    if not prefill:
        for view in (*views, *(global_views or ())):
            if view.next_draft_proposal_tokens.present:
                widths.setdefault(str(view.request_id), view.next_draft_proposal_tokens.value)

    def width_of(view: RequestView) -> int:
        return int(lookup_or(widths, str(view.request_id), view.draft_proposal_tokens) or 0)

    def selected_view(view: RequestView) -> bool:
        if view.padding:
            return False
        return view.phase == "prefill" if prefill else width_of(view) > 0

    active = tuple(view for view in views if selected_view(view))
    all_active = tuple(view for view in (global_views or views) if selected_view(view))
    if not active and not all_active:
        return [], _last_ready(ready), None
    max_req_k = max((width_of(v) for v in all_active), default=0)
    contract = _enforce_draft_execution_contracts(
        runtime, draft, spec_method=spec_method, explicit_method=explicit_method, max_k=max_req_k,
    )
    from mindie_agent.sim.catalog.paired_sfa import independent_draft
    external_context = independent_draft(draft)
    plans = draft_layer_plans(model, kind)
    draft_model, context_prolog_v3 = _build_draft_model(
        model, draft, plans, runtime, machine, external_context=external_context,
    )
    if _is_dspark_block_draft(draft, spec_method):
        if draft.scorer_variant == "dflash2":
            spec_method = "dflash2"
        return _lower_dspark_draft_program(
            frontend, model, draft, draft_model, runtime, active, all_active, ready, prefill=prefill,
            external_context=external_context, context_prolog_v3=context_prolog_v3, replica=replica,
            replay_scope=replay_scope, machine=machine, spec_method=spec_method, assembly=assembly,
            next_proposal_widths=widths,
        )
    return _lower_ar_draft_steps(
        frontend, model, draft, draft_model, plans, runtime, active, all_active, ready, prefill=prefill,
        external_context=external_context, replica=replica, replay_scope=replay_scope, machine=machine,
        assembly=assembly, widths=widths, contract=contract, physical_rank=physical_rank,
    )
