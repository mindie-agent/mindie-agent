# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build attention-residual prefix calls and bank transitions."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple

from mindie_agent.sim.hub.abi_resolver import is_shipping_abi_available
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import NodeId, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import AttnResParams, HyperConnKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeProgramExecution,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef

_DEFAULT_OUTPUT_PORT = PortName("output")

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import NotRequired, Self, TypedDict

    from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan

    class _AttnResContext(TypedDict):
        prefix: str
        stage: int
        layer: int
        model: ModelSpec
        requests: NotRequired[tuple[str, ...]]
        mode: NotRequired[str]
        tokens: NotRequired[int]
        structure_block: NotRequired[str | None]
        attnres_shipping_arch: NotRequired[str]
        source_prefix_width: NotRequired[int]

# Caller citations used when projecting source evidence.
_CALLER_ASCEND_CALLER_REPOSITORY = SourceRef('vllm-ascend', '', '', '')
_CALLER_MODELS_KIMI_K3_PY = SourceRef('', '', 'vllm_ascend/models/kimi_k3.py', '')

IMPLEMENTATION = "ascend_attn_res_prefix"
NATIVE_KIND = "AttnResFwd"
SHIPPING_ARCH_KEY = "attnres_shipping_arch"

CALLER_SHA256 = "be9adc792774f919f443caf483eb2e04e4453617465381f47a482dd4736ec63f"

LIMITATIONS = (
    "capture_library_and_scalar_flags_not_proven",
    "strict_descriptor_contract_not_derived_from_csv",
    "per_owner_load_compute_store_phases_are_serial",
    "cross_core_overlap_is_shared_rate_service_not_a_compiler_schedule",
    "pp1_source_caller_domain",
    "sequence_parallel_ag_rs_and_tokens_local_are_caller_supplied",
    "semantic_vector_lanes_not_isa_latency_or_special_function_throughput",
    "aux_materialization_is_explicit_not_inferred",
    "no_measured_duration_or_bandwidth_fit_is_used",
)


SYSTEM_WORKSPACE_BYTES = 16 * 1024 * 1024  # system reservation, not user tensor


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _attnres_arch_supported(
    arch: str, *, shipping_available: Callable[[str, str], bool] | None = None,
) -> bool:
    """Verify shipping availability for the requested SoC."""
    norm = str(arch or "").strip().upper()
    return (norm in {"A2", "A3", "A5"} and shipping_available is not None
            and shipping_available(NATIVE_KIND, norm))


def source_eligible(
    model: ModelSpec, arch: str, phase: str, *,
    shipping_available: Callable[[str, str], bool] | None = None,
) -> bool:
    """Shared source-domain gate for target graph and ordinary serving."""
    if phase != "decode" or not _attnres_arch_supported(arch, shipping_available=shipping_available):
        return False
    if model.activation_dtype != "bf16":
        return False
    blocks = {p.residual_block_size for p in model.layer_plans}
    if len(blocks) != 1 or next(iter(blocks), 0) < 1:
        return False
    return not any(p.engram or p.hyper_connections for p in model.layer_plans)


def is_excluded(
    runtime: Software | None, *, automatic: bool = True,
    feature_plan: ResolvedFeaturePlan | None = None,
) -> bool:
    """True when runtime exclusions or execution policy disable auto AttnRes prefix fusion."""
    if feature_plan is not None:
        return (
            "attn_res_prefix_fusion" in feature_plan.disabled_feature_ids
            or (automatic and (feature_plan.capture.raw_eager_baseline or not feature_plan.fusions.attn_res_prefix))
        )
    if runtime is None:
        return False
    report_slot = runtime.stack_context.feature_track_report
    if report_slot.present and "attn_res_prefix_fusion" in report_slot.value.explicit_excluded.value_or(()):
        return True
    policy_slot = runtime.execution_overrides.execution_policy
    return (
        automatic
        and policy_slot.present
        and policy_slot.value.automatic_optional_fusions == Slot.of(False)
    )


def _kernel_names(
    value: JsonValue | tuple[str, ...], *, for_membership: bool = False,
) -> Iterable[JsonValue]:
    if isinstance(value, (str, tuple, list, dict)):
        return value
    kind = type(value).__name__
    if for_membership:
        raise TypeError(f"argument of type '{kind}' is not iterable")
    raise TypeError(f"'{kind}' object is not iterable")


def explicit_generic(kernels: Mapping[str, JsonValue]) -> bool:
    recipes = {"attn_res_fwd", "residual_values_fp32", "rmsnorm",
               "attention_residual_scores", "attention_residual_softmax",
               "attention_residual_mix", "attention_residual_output_cast"}
    families = {"gemm", "rmsnorm", "softmax", "elementwise", "cast"}
    return (bool(recipes & set(_kernel_names(kernels.get("recipes", ()))))
            or bool(families & set(_kernel_names(kernels.get("families", ()))))
            or "attn_res_fwd" in _kernel_names(kernels.get("programs", ()), for_membership=True)
            or "recurrent_vector" in _kernel_names(kernels.get("programs", ()), for_membership=True))


def selection(
    runtime: Software, *, model: ModelSpec | None = None, phase: str | None = None,
    machine: Hardware | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
    feature_plan: ResolvedFeaturePlan | None = None,
) -> dict[str, bool] | None:
    """Return explicit or source-backed options, or None.

    Explicit source binding wins on A5 (or synthetic arch-unspecified fixtures)
    and is rejected on non-A5 hardware (A2/A3) so arch35 kernels are never
    priced on A2/A3.  Auto selection requires the shared A5 decode domain.
    """
    bindings = runtime.kernels.get("lowerings", {})
    arch = str(machine.arch_family if machine is not None else "").strip().upper()
    if shipping_available is None:
        shipping_available = is_shipping_abi_available
    if "attention_residual" in _kernel_names(bindings, for_membership=True):
        if is_excluded(runtime, automatic=False, feature_plan=feature_plan):
            return None
        if (arch and arch not in {"GENERIC", "SYNTHETIC"}
                and not _attnres_arch_supported(arch, shipping_available=shipping_available)):
            return None
        from mindie_agent.sim.prediction.frontend.software_bindings import require_selection

        selected = require_selection(bindings, "attention_residual")
        if selected.name != IMPLEMENTATION:
            return None
        value = selected.options.get("optimize_prefill", False)
        if not isinstance(value, bool):
            raise ModelingError("attn_res_optimize_prefill_must_be_boolean")
        return {"optimize_prefill": value}
    if (model is None or phase is None or explicit_generic(runtime.kernels)
            or is_excluded(runtime, feature_plan=feature_plan)):
        return None
    if not source_eligible(model, arch, phase, shipping_available=shipping_available):
        return None
    return {"optimize_prefill": False}


def bank_capacity(model: ModelSpec) -> int:
    block = next((plan.residual_block_size for plan in model.layer_plans
                  if plan.residual_block_size), 0)
    if block < 1:
        raise ModelingError("attn_res_requires_residual_block_size")
    end = max((plan.index for plan in model.layer_plans), default=-1) + 1
    return _ceil_div(end, block)


def block_token_stride(model: ModelSpec, capacity: int) -> int:
    """The source caller allocates a contiguous [T, capacity, H] bank."""
    return capacity * model.hidden_size


def validate_source_shapes(
    *, hidden: int, prefix_width: int, blocks_width: int, proj_width: int,
    norm_width: int, addend_width: int | None, output_norm_width: int | None,
) -> None:
    """Real six-operand AttnResFwd shape contract for the retained source."""
    if prefix_width != hidden:
        raise ModelingError("attn_res_source_prefix_width_mismatch")
    if blocks_width < hidden or blocks_width % hidden:
        raise ModelingError("attn_res_source_blocks_width_mismatch")
    if proj_width != hidden or norm_width != hidden:
        raise ModelingError("attn_res_source_weight_width_mismatch")
    if addend_width not in (None, hidden):
        raise ModelingError("attn_res_source_addend_width_mismatch")
    if output_norm_width not in (None, hidden):
        raise ModelingError("attn_res_source_output_norm_width_mismatch")


def _validate_bank(
    bank_ids: Sequence[str | None], capacity: int, valid: int,
    write_slot: int | None, mix: bool,
) -> None:
    if len(bank_ids) != capacity:
        raise ModelingError("attn_res_bank_ids_require_capacity_slots")
    if valid < 0 or valid > capacity:
        raise ModelingError("attn_res_valid_blocks_out_of_capacity")
    if write_slot is not None:
        if isinstance(write_slot, bool) or not isinstance(write_slot, int):
            raise ModelingError("attn_res_write_slot_invalid")
        if write_slot < 0 or write_slot >= capacity or write_slot < valid:
            raise ModelingError("attn_res_write_slot_requires_next_slot")
    if mix and valid and any(bank_ids[index] is None for index in range(valid)):
        raise ModelingError("attn_res_mixture_requires_written_valid_slots")


class AttnResPointLogicalResult(NamedTuple):
    nodes: tuple[LogicalOpNode, ...]
    hidden_id: str
    raw_prefix_id: str
    materialized_id: str
    bank_ids: tuple[str | None, ...]
    raw_prefix_port: PortName


def _validate_point(
    context: _AttnResContext, *, prefix_id: str, addend_id: str | None,
    bank_ids: Iterable[str | None], valid_blocks: int, write_slot: int | None,
    output_norm: bool, mix: bool, tokens_local_value: int, capacity: int, stride: int,
) -> tuple[str, tuple[str | None, ...]]:
    model = context["model"]
    if model.activation_dtype != "bf16":
        raise ModelingError("attn_res_source_requires_bf16")
    hidden = model.hidden_size
    if tokens_local_value < 0 or hidden < 1 or capacity < 1:
        raise ModelingError("attn_res_point_geometry_invalid")
    if stride < capacity * hidden:
        raise ModelingError("attn_res_token_stride_smaller_than_capacity_rows")
    if not prefix_id:
        raise ModelingError("attn_res_point_requires_prefix")
    raw_width = context.get("source_prefix_width")
    source_prefix_width = hidden if raw_width is None else raw_width
    validate_source_shapes(
        hidden=hidden, prefix_width=source_prefix_width,
        blocks_width=capacity * hidden, proj_width=hidden, norm_width=hidden,
        addend_width=hidden if addend_id is not None else None,
        output_norm_width=hidden if output_norm else None)
    banks = tuple(bank_ids)
    _validate_bank(banks, capacity, valid_blocks, write_slot, mix)
    raw_mode = context.get("mode")
    phase = "prefill" if raw_mode is None else raw_mode
    return phase, banks


def _logical_role(phase: str) -> LogicalRole:
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def attn_res_point_logical(
    context: _AttnResContext, *, prefix_id: str, addend_id: str | None,
    bank_ids: Iterable[str | None], valid_blocks: int, write_slot: int | None,
    output_norm: bool, mix: bool, materialize: bool, tokens_local: int,
    bank_capacity: int, block_token_stride: int, optimize_prefill: bool = False,
    prefix_port: PortName = _DEFAULT_OUTPUT_PORT,
) -> AttnResPointLogicalResult:
    """Build one native AttnResFwd call and its explicit bank transition as pure SSA LogicalOpNode."""
    mode, banks = _validate_point(
        context, prefix_id=prefix_id, addend_id=addend_id, bank_ids=bank_ids,
        valid_blocks=valid_blocks, write_slot=write_slot,
        output_norm=output_norm, mix=mix,
        tokens_local_value=tokens_local, capacity=bank_capacity,
        stride=block_token_stride)
    bank_rows: tuple[str | None, ...] = tuple(banks[index] for index in range(valid_blocks)) if mix else ()
    dep_ids: tuple[str | None, ...] = (
        prefix_id, *((addend_id,) if addend_id is not None else ()), *bank_rows,
    )
    unique_deps: dict[str, None] = {dep: None for dep in dep_ids if dep is not None}
    deps = tuple(unique_deps)
    op_id = context["prefix"] + ".attn_res_fwd"
    raw_id = op_id if addend_id is not None else prefix_id
    raw_port = PortName("prefix_out") if addend_id is not None else prefix_port
    materialized_id = op_id
    hidden = context["model"].hidden_size
    output_shape = (tokens_local, hidden)
    dtype = Slot.of(DTypeCode.BF16)
    inputs = [
        TensorGeometry(
            PortName("prefix_sum"), dtype, Slot.of(output_shape), producer=Slot.of(NodeId(prefix_id)),
            producer_port=Slot.of(prefix_port),
        ),
        TensorGeometry(PortName("block_residual"), dtype, Slot.of((tokens_local, bank_capacity, hidden))),
        TensorGeometry(PortName("proj_weight"), dtype, Slot.of((1, hidden))),
        TensorGeometry(PortName("norm_weight"), dtype, Slot.of((hidden,))),
    ]
    if addend_id is not None:
        inputs.append(TensorGeometry(
            PortName("addend"), dtype, Slot.of(output_shape), producer=Slot.of(NodeId(addend_id)),
        ))
    if output_norm:
        inputs.append(TensorGeometry(PortName("output_norm_weight"), dtype, Slot.of((hidden,))))
    outputs = [
        TensorGeometry(PortName("hidden_states"), dtype, Slot.of(output_shape)),
        TensorGeometry(
            PortName("prefix_out"), dtype, Slot.of(output_shape), producer=Slot.of(NodeId(raw_id)),
            producer_port=Slot.of(raw_port),
        ),
        TensorGeometry(
            PortName("materialized"), dtype, Slot.of(output_shape),
            producer_port=Slot.of(PortName("hidden_states")) if not materialize else EMPTY_SLOT,
        ),
    ]
    if write_slot is not None:
        outputs.append(TensorGeometry(
            PortName("block_residual"), dtype, Slot.of((tokens_local, bank_capacity, hidden)),
            data_version=Slot.of(write_slot),
        ))
    requests = tuple(context["requests"]) if "requests" in context else ()
    raw_shipping_arch = context.get("attnres_shipping_arch")
    shipping_arch = raw_shipping_arch if raw_shipping_arch is not None else ""
    source_decl = DeclarationSource(
        name=NATIVE_KIND, repository=_CALLER_ASCEND_CALLER_REPOSITORY.repository,
        path=_CALLER_MODELS_KIMI_K3_PY.relative_path, sha256=CALLER_SHA256,
        symbol="AttnResFwd",
    )
    ssa = LogicalGraphBuilder(
        layer_idx=context["layer"], role=_logical_role(mode),
        stage=context["stage"], requests=requests,
    )
    ssa_inputs = tuple(
        (
            geom.port,
            ssa.input(
                geom.port.value, geom.shape.value, geom.dtype.value,
                producer=geom.producer.value if geom.producer.present else None,
                port=geom.producer_port.value_or(_DEFAULT_OUTPUT_PORT),
            ),
        )
        for geom in inputs
    )
    ssa_call = NativeCallDeclaration(
        abi_id=Slot.of(NATIVE_KIND), implementation=Slot.of(IMPLEMENTATION),
        source=Slot.of(source_decl), inputs=tuple(inputs), outputs=tuple(outputs),
        native_kinds=(NATIVE_KIND,),
    )
    ssa.native_vector(
        ssa_inputs, family=OpFamilyId("attn_res_prefix"),
        native_call=Slot.of(ssa_call), extra_deps=tuple(NodeId(dep) for dep in deps),
        name=op_id,
    )
    (raw_node,) = ssa.emit_logical_nodes()
    node = replace(
        raw_node,
        data_deps=deps,
        source_boundary="kernel",
        ports=OpPortContract(
            tensor_inputs=tuple(inputs), tensor_outputs=tuple(outputs),
            primary_output=Slot.of(PortName("hidden_states")),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName(NATIVE_KIND)),
                implementation=Slot.of(IMPLEMENTATION),
                source=Slot.of(source_decl),
                program_execution=Slot.of(NativeProgramExecution(submitted_kernels=Slot.of(1))),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(hyper_connection=Slot.of(HyperConnKernelSpec(
                variant="attn_res_prefix", tokens=tokens_local, hidden_size=hidden,
                attn_res=Slot.of(AttnResParams(
                    bank_capacity, valid_blocks if mix else 0, block_token_stride,
                    fuse_add=addend_id is not None, output_norm=output_norm, fused_chain=True,
                    save_materialized=materialize, optimize_prefill=optimize_prefill,
                )),
            )))),
        ),
        provenance=OpaqueProvenance.from_pairs((
            (SHIPPING_ARCH_KEY, shipping_arch),
            *(("limitation", limitation) for limitation in LIMITATIONS),
        )),
    )
    bank_outputs = list(banks)
    if write_slot is not None:
        bank_outputs[write_slot] = op_id
    return AttnResPointLogicalResult((node,), op_id, raw_id, materialized_id, tuple(bank_outputs), raw_port)


@dataclass
class AttnResFrontendState:
    """The caller's cross-layer prefix/pending-MLP state machine."""

    model: ModelSpec
    runtime: Software
    tokens: int
    tokens_local: int
    mode: str
    requests: tuple[str, ...]
    optimize_prefill: bool
    capacity: int
    stride: int
    block_size: int
    prefix_id: str
    bank_ids: tuple[str | None, ...]
    prefix_port: PortName = _DEFAULT_OUTPUT_PORT
    pending_mlp_id: str | None = None
    clear_before_attention: bool = False
    shipping_arch: str = ""

    @classmethod
    def start(
        cls, *, model: ModelSpec, runtime: Software, ready: str, tokens: int,
        mode: str, requests: Iterable[str], optimize_prefill: bool = False,
        machine: Hardware | None = None,
    ) -> Self:
        if runtime.parallel.pp < 1:
            raise ModelingError("attn_res_source_caller_requires_pp1")
        block = next((plan.residual_block_size for plan in model.layer_plans
                      if plan.residual_block_size), 0)
        if block < 1:
            raise ModelingError("attn_res_requires_residual_block_size")
        if any((plan.residual_block_size != block or plan.engram
                or plan.hyper_connections) for plan in model.layer_plans):
            raise ModelingError("attn_res_selected_semantics_unsupported_for_layer")
        capacity = bank_capacity(model)
        shipping_arch = ""
        if machine is not None:
            arch = str(machine.arch_family or "").strip().upper()
            if _attnres_arch_supported(arch, shipping_available=is_shipping_abi_available):
                shipping_arch = arch
        else:
            shipping_arch = runtime.execution_overrides.attnres_shipping_arch
        return cls(model, runtime, tokens, tokens, mode,
                   tuple(requests), bool(optimize_prefill and mode == "prefill"), capacity,
                   block_token_stride(model, capacity), block, ready,
                   (None,) * capacity, shipping_arch=shipping_arch)

    def _context(
        self, prefix: str, layer: LayerPlan, stage: int, structure_block: str | None,
    ) -> _AttnResContext:
        return {
            "prefix": prefix, "stage": stage, "layer": layer.index,
            "requests": self.requests, "model": self.model,
            "mode": self.mode,
            "tokens": self.tokens, "structure_block": structure_block,
            "attnres_shipping_arch": self.shipping_arch,
        }

    def prepare_logical(
        self, *, prefix: str, layer: LayerPlan, stage: int, materialize: bool = False,
    ) -> AttnResPointLogicalResult:
        """Emit pure SSA pre-attention residual point and advance bank state."""
        block = self.block_size
        boundary = layer.index == 0 or layer.index % self.block_size == 0
        valid = _ceil_div(layer.index, block)
        slot = layer.index // block if boundary else None
        result = attn_res_point_logical(
            self._context(prefix, layer, stage, "attention"),
            prefix_id=self.prefix_id, prefix_port=self.prefix_port, addend_id=self.pending_mlp_id,
            bank_ids=self.bank_ids, valid_blocks=valid, write_slot=slot,
            output_norm=True, mix=True, materialize=materialize,
            tokens_local=self.tokens_local, bank_capacity=self.capacity,
            block_token_stride=self.stride, optimize_prefill=self.optimize_prefill,
        )
        self.prefix_id = result.raw_prefix_id
        self.prefix_port = result.raw_prefix_port
        self.bank_ids = result.bank_ids
        self.pending_mlp_id = None
        self.clear_before_attention = boundary
        return result

    def attention_added_logical(
        self, *, prefix: str, layer: LayerPlan, stage: int, attention_id: str,
        materialize: bool = False,
    ) -> AttnResPointLogicalResult:
        """Emit pure SSA post-attention residual point and advance bank state."""
        block = self.block_size
        boundary = self.clear_before_attention
        valid = _ceil_div(layer.index, block) + int(boundary)
        result = attn_res_point_logical(
            self._context(prefix, layer, stage, "ffn"),
            prefix_id=attention_id if boundary else self.prefix_id,
            prefix_port=_DEFAULT_OUTPUT_PORT if boundary else self.prefix_port,
            addend_id=None if boundary else attention_id,
            bank_ids=self.bank_ids, valid_blocks=valid, write_slot=None,
            output_norm=True, mix=True, materialize=materialize,
            tokens_local=self.tokens_local, bank_capacity=self.capacity,
            block_token_stride=self.stride, optimize_prefill=self.optimize_prefill,
        )
        self.prefix_id = result.raw_prefix_id
        self.prefix_port = result.raw_prefix_port
        self.bank_ids = result.bank_ids
        self.clear_before_attention = False
        return result

    def defer_mlp(self, mlp_id: str) -> None:
        if self.pending_mlp_id is not None:
            raise ModelingError("attn_res_pending_mlp_must_be_absorbed_once")
        self.pending_mlp_id = mlp_id

    def set_transferred_prefix(self, prefix_id: str) -> None:
        self.prefix_id = prefix_id
        self.prefix_port = _DEFAULT_OUTPUT_PORT

    def final_logical(self, *, prefix: str, last_layer: LayerPlan, stage: int) -> AttnResPointLogicalResult:
        """Emit pure SSA final residual merge point."""
        return attn_res_point_logical(
            self._context(prefix, last_layer, stage, "ffn"),
            prefix_id=self.prefix_id, prefix_port=self.prefix_port, addend_id=self.pending_mlp_id,
            bank_ids=self.bank_ids,
            valid_blocks=_ceil_div(last_layer.index + 1, self.block_size),
            write_slot=None, output_norm=False, mix=True, materialize=False,
            tokens_local=self.tokens_local, bank_capacity=self.capacity,
            block_token_stride=self.stride, optimize_prefill=self.optimize_prefill,
        )
