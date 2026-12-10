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
from mindie_agent.sim.ir.domain_types import NodeId, SymbolName
from mindie_agent.sim.ir.leaf_specs import AttnResParams, HyperConnKernelSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeProgramExecution,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field, freeze_json
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.operators import OpSpec

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import NotRequired, Self, TypedDict

    from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan

    _AttnResSource = dict[str, str | bool | dict[str, str]]
    _PointView = dict[str, int | str | Mapping[str, int | str | tuple[int, ...] | tuple[str, ...] | None]]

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
_CALLER_CSRC_ATTENTION_ATTN_RES_FWD = SourceRef('', '', 'vllm_ascend/csrc/attention/attn_res_fwd', '')
_CALLER_MODELS_KIMI_K3_PY = SourceRef('', '', 'vllm_ascend/models/kimi_k3.py', '')

IMPLEMENTATION = "ascend_attn_res_prefix"
RECIPE = "attn_res_fwd"
NATIVE_KIND = "AttnResFwd"
SHIPPING_ARCH_KEY = "attnres_shipping_arch"
GROUP_ROLE = "attn_res_prefix_point"

CALLER_SHA256 = "be9adc792774f919f443caf483eb2e04e4453617465381f47a482dd4736ec63f"
SOURCE: _AttnResSource = {
    "repository": _CALLER_ASCEND_CALLER_REPOSITORY.repository,
    "caller_sha256": CALLER_SHA256,
    "caller": {
        "path": _CALLER_MODELS_KIMI_K3_PY.relative_path,
        "lines": "650-830,1030-1150",
        "sha256": CALLER_SHA256,
    },
    "operator": {
        "common_sha256": "f8abf2be43c0e0a70a19df4d4d1cdab518dc939fee6612aabcaf1f6e090e53a2",
        "tiling_sha256": "3249e4f252af0c68187b8caa7a00f63592a42c231fefecc28b7b1e7609b60669",
        "resident_sha256": "bb5a40a14e3d5637ab9deff26b77e8e3a305500f9c582a3274d7bf0b23840d94",
        "reload_sha256": "e346cd0db6eeedcfffaf911a07f6ddf4e34475c69677f73cb9e279f39641f070",
        "path": _CALLER_CSRC_ATTENTION_ATTN_RES_FWD.relative_path,
    },
    "scope": "source_compatible_declaration; not_capture_binary_identity",
    "capture_flags_proven": False,
}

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
    entries = runtime.metadata if runtime is not None else ()
    report_field = declared_field(entries, "feature_track_report").value_or({})
    report: Mapping[str, JsonValue] = report_field if isinstance(report_field, dict) else {}
    excluded = report["explicit_excluded"] if "explicit_excluded" in report and report["explicit_excluded"] else ()
    if "attn_res_prefix_fusion" in _kernel_names(excluded, for_membership=True):
        return True
    policy_field = declared_field(entries, "execution_policy").value_or({})
    policy: Mapping[str, JsonValue] = policy_field if isinstance(policy_field, dict) else {}
    return automatic and ("automatic_optional_fusions" in policy and policy["automatic_optional_fusions"] is False)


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


class AttnResPointResult(NamedTuple):
    ops: tuple[OpSpec, ...]
    hidden_id: str
    raw_prefix_id: str
    materialized_id: str
    bank_ids: tuple[str | None, ...]


def _point_view(
    context: _AttnResContext, *, prefix_id: str, addend_id: str | None,
    bank_ids: Iterable[str | None], valid_blocks: int, write_slot: int | None,
    output_norm: bool, mix: bool, materialize: bool, tokens_local_value: int,
    capacity: int, stride: int, optimize_prefill: bool,
) -> tuple[_PointView, tuple[str | None, ...]]:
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
    source_prefix_width = context.get("source_prefix_width", hidden)
    validate_source_shapes(
        hidden=hidden, prefix_width=source_prefix_width,
        blocks_width=capacity * hidden, proj_width=hidden, norm_width=hidden,
        addend_width=hidden if addend_id is not None else None,
        output_norm_width=hidden if output_norm else None)
    banks = tuple(bank_ids)
    _validate_bank(banks, capacity, valid_blocks, write_slot, mix)
    view: _PointView = {
        "tokens": context.get("tokens", tokens_local_value),
        "tokens_local": tokens_local_value,
        "hidden": hidden,
        "valid_blocks": valid_blocks,
        "bank_capacity": capacity,
        "block_token_stride": stride,
        "fuse_add": addend_id is not None,
        "block_write_idx": -1 if write_slot is None else write_slot,
        "mix": bool(mix),
        "output_norm": bool(output_norm),
        "save_materialized": bool(materialize),
        "optimize_prefill": bool(optimize_prefill),
        "phase": context.get("mode", "prefill"),
        "requested_optimize_prefill": bool(optimize_prefill),
        "system_workspace_bytes": SYSTEM_WORKSPACE_BYTES,
        "user_fp32_workspace_bytes": 0,
        "stored_dtype": model.activation_dtype,
        "working_dtype": "fp32",
        "rounding": "bf16_after_add_and_mix",
        "dtype": model.activation_dtype,
        "attn_res_source_abi": {
            "prefix_sum": (tokens_local_value, hidden),
            "block_residual": (tokens_local_value, capacity, hidden),
            "proj_weight": (1, hidden),
            "norm_weight": (hidden,),
            "addend": (tokens_local_value, hidden) if addend_id is not None else None,
            "output_norm": (hidden,) if output_norm else None,
            "returns": ("hidden_states", "prefix_out", "materialized"),
            "prefix_width": hidden,
            "dynamic_prefix_width_supported": False,
            "dtype": "bf16",
        },
    }
    return view, banks


def _attnres_work(
    op: OpSpec, *, rows: int, hidden: int, history: int, fuse_add: bool,
    output_norm: bool, bank_write: bool, save_materialized: bool,
) -> OpSpec:
    """Count compulsory tensor traffic and owner-independent vector work."""
    if not rows:
        return op
    row = int(dtype_bytes(op.dtype)) * hidden
    weights = (2 * bool(history) + output_norm) * row
    reads = rows * (1 + fuse_add + history) * row + weights
    writes = rows * (1 + fuse_add + bank_write + save_materialized) * row
    work = AttnResParams(history, history, fuse_add=fuse_add, output_norm=output_norm).arithmetic(rows, hidden)
    return replace(op, hbm_bytes=float(reads + writes), mte2_bytes=float(reads),
                   mte3_bytes=float(writes), vector_ops=float(sum(work)))


def attn_res_point(
    context: _AttnResContext, *, prefix_id: str, addend_id: str | None,
    bank_ids: Iterable[str | None], valid_blocks: int, write_slot: int | None,
    output_norm: bool, mix: bool, materialize: bool, tokens_local: int,
    bank_capacity: int, block_token_stride: int, optimize_prefill: bool = False,
) -> AttnResPointResult:
    """Build one native AttnResFwd call and its explicit bank transition.

    ``bank_ids`` is one entry per physical capacity slot. Only ``valid_blocks``
    older rows feed the mixture; the current prefix is the extra row. The
    returned raw-prefix/materialized ids alias input/output exactly when the
    source does (no addend, or no save_materialized).
    """
    view, banks = _point_view(
        context, prefix_id=prefix_id, addend_id=addend_id, bank_ids=bank_ids,
        valid_blocks=valid_blocks, write_slot=write_slot,
        output_norm=output_norm, mix=mix, materialize=materialize,
        tokens_local_value=tokens_local, capacity=bank_capacity,
        stride=block_token_stride, optimize_prefill=optimize_prefill)
    bank_rows: tuple[str | None, ...] = tuple(banks[index] for index in range(valid_blocks)) if mix else ()
    # _validate_bank verifies that every referenced bank row has been written.
    dep_ids: tuple[str | None, ...] = (
        prefix_id, *((addend_id,) if addend_id is not None else ()), *bank_rows,
    )
    unique_deps: dict[str, None] = {dep: None for dep in dep_ids if dep is not None}
    deps = tuple(unique_deps)
    op_id = context["prefix"] + ".attn_res_fwd"
    raw_id = op_id if addend_id is not None else prefix_id
    materialized_id = op_id
    hidden = context["model"].hidden_size
    output_shape = (tokens_local, hidden)
    dtype = Slot.of(DTypeCode.BF16)
    inputs = [
        TensorGeometry(
            PortName("prefix_sum"), dtype, Slot.of(output_shape), producer=Slot.of(NodeId(prefix_id)),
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
    mode = str(view["phase"])
    requests = tuple(context["requests"]) if "requests" in context else ()
    raw_shipping_arch = context.get("attnres_shipping_arch")
    shipping_arch = raw_shipping_arch if raw_shipping_arch is not None else ""
    op = OpSpec(
        op_id=op_id, family="attn_res_prefix",
        phase=mode, stage=context["stage"],
        layer=context["layer"], requests=requests,
        semantic_shape=output_shape,
        local_shape=output_shape,
        padded_shape=output_shape,
        launch_shape=output_shape,
        deps=deps, recipe=RECIPE, source_boundary="kernel",
        dtype=context["model"].activation_dtype, precision_abi=EMPTY_SLOT,
        layout="contiguous",
        coverage="complete_source_call",
        returns=("hidden_states", "prefix_out", "materialized"),
        ports=OpPortContract(tensor_inputs=tuple(inputs), tensor_outputs=tuple(outputs)),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName(NATIVE_KIND)),
                implementation=Slot.of(IMPLEMENTATION),
                source=Slot.of(DeclarationSource(
                    name=NATIVE_KIND, repository=_CALLER_ASCEND_CALLER_REPOSITORY.repository,
                    path=_CALLER_MODELS_KIMI_K3_PY.relative_path, sha256=CALLER_SHA256,
                    symbol="AttnResFwd",
                )),
                program_execution=Slot.of(NativeProgramExecution(submitted_kernels=Slot.of(1))),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(hyper_connection=Slot.of(HyperConnKernelSpec(
                variant="attn_res_prefix", tokens=tokens_local, hidden_size=hidden,
                attn_res=Slot.of(AttnResParams(
                    bank_capacity, valid_blocks if mix else 0, block_token_stride,
                    fuse_add=addend_id is not None, output_norm=output_norm,
                )),
            )))),
        ),
        provenance=OpaqueProvenance.from_pairs((
            (SHIPPING_ARCH_KEY, shipping_arch),
            *(("limitation", limitation) for limitation in LIMITATIONS),
        )),
        notes=(
            "source: retained AttnResFwd caller and AIV-only arch35 kernel",
            "one native point launch; no cube GEMM and no FP32-v user workspace",
            "serial per-owner load/compute/store phases, shared-rate contention",
        ),
    )
    op = _attnres_work(
        op, rows=tokens_local, hidden=context["model"].hidden_size,
        history=valid_blocks if mix else 0, fuse_add=addend_id is not None,
        output_norm=output_norm, bank_write=write_slot is not None,
        save_materialized=materialize,
    )
    ops = [op]
    declare_group(
        ops, key=op_id + ".group", role=GROUP_ROLE, family="attn_res_prefix",
        members=(op_id,), entries=(op_id,), anchor=op_id, view=freeze_json(project_json(view)),
        implementation={"native_kind": NATIVE_KIND,
                        "conditions": {"scope": "full_source_call"}},
        source=freeze_json(project_json(SOURCE)), block=context.get("structure_block"),
        scope_role="residual",
        coverage={"kind": "complete_subgraph", "limitations": list(LIMITATIONS)},
    )
    bank_outputs = list(banks)
    if write_slot is not None:
        bank_outputs[write_slot] = op_id
    return AttnResPointResult(tuple(ops), op_id, raw_id, materialized_id,
                       tuple(bank_outputs))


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
            raw_arch = declared_field(runtime.metadata, SHIPPING_ARCH_KEY).value_or("")
            if isinstance(raw_arch, str):
                shipping_arch = raw_arch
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

    def prepare(
        self, *, prefix: str, layer: LayerPlan, stage: int, materialize: bool = False,
    ) -> AttnResPointResult:
        block = self.block_size
        boundary = layer.index == 0 or layer.index % self.block_size == 0
        valid = _ceil_div(layer.index, block)
        slot = layer.index // block if boundary else None
        result = attn_res_point(
            self._context(prefix, layer, stage, "attention"),
            prefix_id=self.prefix_id, addend_id=self.pending_mlp_id,
            bank_ids=self.bank_ids, valid_blocks=valid, write_slot=slot,
            output_norm=True, mix=True, materialize=materialize,
            tokens_local=self.tokens_local, bank_capacity=self.capacity,
            block_token_stride=self.stride,
            optimize_prefill=self.optimize_prefill)
        self.prefix_id = result.raw_prefix_id
        self.bank_ids = result.bank_ids
        self.pending_mlp_id = None
        self.clear_before_attention = boundary
        return result

    def attention_added(
        self, *, prefix: str, layer: LayerPlan, stage: int, attention_id: str,
        materialize: bool = False,
    ) -> AttnResPointResult:
        block = self.block_size
        boundary = self.clear_before_attention
        valid = _ceil_div(layer.index, block) + int(boundary)
        result = attn_res_point(
            self._context(prefix, layer, stage, "ffn"),
            prefix_id=attention_id if boundary else self.prefix_id,
            addend_id=None if boundary else attention_id,
            bank_ids=self.bank_ids, valid_blocks=valid, write_slot=None,
            output_norm=True, mix=True, materialize=materialize,
            tokens_local=self.tokens_local, bank_capacity=self.capacity,
            block_token_stride=self.stride,
            optimize_prefill=self.optimize_prefill)
        self.prefix_id = result.raw_prefix_id
        self.bank_ids = result.bank_ids
        self.clear_before_attention = False
        return result

    def defer_mlp(self, mlp_id: str) -> None:
        if self.pending_mlp_id is not None:
            raise ModelingError("attn_res_pending_mlp_must_be_absorbed_once")
        self.pending_mlp_id = mlp_id

    def final(self, *, prefix: str, last_layer: LayerPlan, stage: int) -> AttnResPointResult:
        return attn_res_point(
            self._context(prefix, last_layer, stage, "ffn"),
            prefix_id=self.prefix_id, addend_id=self.pending_mlp_id,
            bank_ids=self.bank_ids,
            valid_blocks=_ceil_div(last_layer.index + 1, self.block_size),
            write_slot=None, output_norm=False, mix=True, materialize=False,
            tokens_local=self.tokens_local, bank_capacity=self.capacity,
            block_token_stride=self.stride,
            optimize_prefill=self.optimize_prefill)
