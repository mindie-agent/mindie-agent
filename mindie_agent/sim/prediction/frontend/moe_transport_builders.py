# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical token partitions and overlapping EP expert operators."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, SupportsFloat, SupportsIndex

from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.ir import (
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
)
from mindie_agent.sim.ir.affine_legalize import BITS_PER_BYTE
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import VectorTermBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import fusion_regions
from mindie_agent.sim.prediction.frontend.expert_overlap import (
    down_overlap_columns,
    overlap_row_cut,
)
from mindie_agent.sim.prediction.frontend.local_expert_reduce import ssa_logical_role
from mindie_agent.sim.prediction.frontend.moe_caller_plan import (
    ALLGATHER_KIND,
    ALLTOALL_KIND,
    AllGatherTokenPartition,
)
from mindie_agent.sim.prediction.frontend.moe_caller_plan import MC2_PARTITION_KIND as KIND
from mindie_agent.sim.prediction.frontend.moe_transport_config import allgather_input_quantization
from mindie_agent.sim.prediction.operators.moe_routing.leaf import RoutingPolicy
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.runtime_features import split_routing_features

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.sharding.sequence_parallel import SequenceParallelPlan
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.stack import StackPairs, StackValue

_UNIFORM_SHARE_TOL = 1e-12
_MATRIX_SHAPE_ALIGNMENT = 16
_MATRIX_SHAPE_RANK = 3
_LOGITS_DTYPE_ALIASES = MappingProxyType({"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"})
_PREPARE_FINALIZE_SOURCE = SourceRef(
    repository="vllm-ascend", revision="175ef4d49c2072f9233619636f0309f4f88b4e2c",
    relative_path="vllm_ascend/ops/fused_moe/prepare_finalize.py",
    source_sha256="88560c839172f5b433753c796d17a5d41278204f33b2e9ca9d4b2af9ccbe16d8",
)
_ROUTED_EXPERTS_SOURCE = SourceRef(
    repository="vllm-ascend", revision=_PREPARE_FINALIZE_SOURCE.revision,
    relative_path="vllm_ascend/ops/fused_moe/routed_experts.py",
    source_sha256="c5d0bce5c8ef7ceebc0711d45d919a21dca7ea5c3a36822a60977a8120a67006",
)
SOURCE: Mapping[str, str | tuple[int, ...]] = MappingProxyType({
    "repository": _PREPARE_FINALIZE_SOURCE.repository, "revision": "8c30e4f491f73cba737a1dacc522894e437cdf3d",
    "path": _PREPARE_FINALIZE_SOURCE.relative_path, "prepare_lines": (291, 306), "finalize_lines": (196, 228, 316, 325),
    "routing_path": _ROUTED_EXPERTS_SOURCE.relative_path, "routing_lines": (656, 675, 713, 717),
    "scope": "independent_source_semantics; not_capture_binary_identity",
})
ALLTOALL_SOURCE: Mapping[str, str | tuple[int, ...]] = MappingProxyType({
    "repository": _PREPARE_FINALIZE_SOURCE.repository, "revision": _PREPARE_FINALIZE_SOURCE.revision,
    "path": _PREPARE_FINALIZE_SOURCE.relative_path, "sha256": _PREPARE_FINALIZE_SOURCE.source_sha256,
    "symbol": "PrepareAndFinalizeWithAll2All", "prepare_lines": (158, 180), "finalize_lines": (210, 225),
    "scope": "TP-divisible input; independent_source_semantics; not_capture_binary_identity",
})


if TYPE_CHECKING:
    class _ReplaceParallel(Protocol):
        def __call__(self, spec: ParallelSpec, /, *, cp: Slot[int], ep: int) -> ParallelSpec: ...


@dataclass(frozen=True, slots=True)
class _MoeTokenPartition:
    full_rows: int
    local_rows: int
    tp: int
    gather_output_materialization: str = "view"
    padding: str = "none"
    kind: str = KIND
    padding_implementation: str = "concat"
    ep: int = 0
    logits_dtype: str = ""
    activation_tensor_rows: int = 0
    activation_owners: int = 0
    producer_logits_dtype: str = ""
    destination_rank_shares: tuple[float, ...] = ()

    @property
    def caller(self) -> op_enums.MoeTransportRole:
        return "mc2" if self.kind == KIND else "alltoall"

    @property
    def source(self) -> Mapping[str, str | tuple[int, ...]]:
        return SOURCE if self.kind == KIND else ALLTOALL_SOURCE

    @property
    def allocated_rows(self) -> int:
        return self.local_rows * self.tp

    @property
    def valid_per_rank(self) -> tuple[int, ...]:
        return tuple(max(0, min(self.local_rows, self.full_rows - r * self.local_rows))
                     for r in range(self.tp))

    def metadata(self) -> StackPairs:
        return (("moe_token_partition", project_json({
            "kind": self.kind, "full_rows": self.full_rows, "local_rows": self.local_rows,
            "source_local_rows": self.local_rows, "tp": self.tp, "source_partitions": 1, "padding": self.padding,
            "routing_realization_token_scope": "replica_before_caller_tp_slice",
            "allocated_rows": self.allocated_rows, "valid_rows": self.full_rows,
            **({"padding_implementation": self.padding_implementation} if self.padding_implementation != "concat" else {}),
            "valid_rows_per_rank": self.valid_per_rank, "gather_output_materialization": self.gather_output_materialization,
            "source": self.source,
            **({"activation_tensor_rows": self.activation_tensor_rows} if self.activation_tensor_rows else {}),
            **({"activation_owners": self.activation_owners} if self.activation_owners else {}),
        })),)

    def _execution(self, *, kernel: str = "", vector: bool = False) -> op_execution_contracts.OpExecutionContract:
        return op_execution_contracts.OpExecutionContract(
            lowering=op_execution_contracts.OpLoweringContract(
                implementation=Slot.of(self.kind), native_kind=Slot.of(SymbolName(kernel)) if kernel else EMPTY_SLOT,
                invocation_class=Slot.of("vector") if vector else EMPTY_SLOT,
                source=Slot.of(op_domain_contracts.DeclarationSource(
                    name=self.kind, repository=_PREPARE_FINALIZE_SOURCE.repository, revision=_PREPARE_FINALIZE_SOURCE.revision,
                    path=_PREPARE_FINALIZE_SOURCE.relative_path, sha256=_PREPARE_FINALIZE_SOURCE.source_sha256,
                )),
            ),
            moe=op_execution_contracts.OpMoeContract(moe_route=Slot.of(op_domain_contracts.MoeTransportGeometry(
                kind=Slot.of("mc2_tp_slice" if self.kind == KIND else "alltoall_tp_slice"), role=Slot.of(self.caller),
                world_size=Slot.of(self.tp), logical_rows=Slot.of(self.full_rows), physical_rows=Slot.of(self.allocated_rows),
            ))),
            token_work=op_execution_contracts.OpTokenWorkContract(token_aligned_rows=Slot.of(self.allocated_rows)),
        )

    def _sharding(self, *, gathered: bool = False) -> op_contracts.OpShardingContract:
        axis = Slot.of(AxisName("tp"))
        return op_contracts.OpShardingContract(
            group_axis=axis if gathered else EMPTY_SLOT, tp=Slot.of(self.tp), rank_owned_rows=Slot.of(self.local_rows),
            steps=Slot.of(self.tp - 1) if gathered else EMPTY_SLOT,
            sequence_parallel=Slot.of(op_contracts.SequenceParallelDeclaration(
                enabled=True, axis=axis, degree=Slot.of(self.tp), gathered=Slot.of(gathered),
            )),
        )

    def prepare_logical(
        self, *, prefix: str, input_id: str, logits_id: str, width: int, experts: int,
        stage: int, layer: int, requests: tuple[str, ...], phase: str, dtype: str, logits_dtype: str,
    ) -> tuple[LogicalOpNode, ...]:
        """Emit pure SSA logits cast, optional pad/concat, and local TP token views."""
        producer_dt = _canonical_logits_dtype(self.producer_logits_dtype)
        target_logits_dtype = self.logits_dtype or logits_dtype
        target_dt = _canonical_logits_dtype(target_logits_dtype)
        resolved_logits_dtype = (
            self.producer_logits_dtype or logits_dtype
            if self.allocated_rows == self.full_rows else target_logits_dtype
        )
        role = ssa_logical_role(phase)
        prepared: list[LogicalOpNode] = []
        if self.allocated_rows != self.full_rows and producer_dt and target_dt and producer_dt != target_dt:
            cast_id = prefix + f".{self.caller}_logits_cast"
            cast_builder = LogicalGraphBuilder(layer_idx=layer, role=role, stage=stage, requests=requests)
            cast_in = cast_builder.input("x", (self.full_rows, experts), parse_dtype_code(producer_dt), producer=NodeId(logits_id))
            cast_builder.native_vector(
                ((PortName("x"), cast_in),), family=OpFamilyId("cast"),
                output_dtype=Slot.of(parse_dtype_code(target_dt)), name=cast_id,
            )
            (cast_node,) = cast_builder.emit_logical_nodes(stage=stage, requests=requests)
            prepared.append(replace(
                cast_node, ports=op_contracts.EMPTY_OP_PORT_CONTRACT, sharding=self._sharding(),
                execution=replace(self._execution(vector=True), lowering=replace(
                    self._execution(vector=True).lowering, semantic_family=Slot.of(OpFamilyId("cast")),
                )),
                quant=op_contracts.OpQuantContract(
                    input_format=Slot.of(op_enums.parse_numeric_format(producer_dt)),
                    output_format=Slot.of(op_enums.parse_numeric_format(target_dt)),
                ),
            ))
            logits_id = cast_id

        def view_node(suffix: str, dependency: str, columns: int, element_dtype: str) -> LogicalOpNode:
            dtype_code = parse_dtype_code(element_dtype)
            padded = self.allocated_rows != self.full_rows
            builder = LogicalGraphBuilder(layer_idx=layer, role=role, stage=stage, requests=requests)
            functional = self.padding_implementation == "pad_v3"
            if padded:
                pad_id = prefix + suffix.replace("_view", "_pad")
                src_shape, dst_shape = (self.full_rows, columns), (self.allocated_rows, columns)
                raw_in = builder.input("src", src_shape, dtype_code, producer=NodeId(dependency))
                if functional:
                    extra = math.prod(dst_shape) - math.prod(src_shape)
                    bits = round(BITS_PER_BYTE * dtype_bytes(dtype_code))
                    placement = Slot.of(BitAffineIndexMap(
                        src_shape, 0, BitAffineIndexMap.dense_strides(dst_shape, bits), bits,
                    )) if 0 not in src_shape else EMPTY_SLOT
                    src_val = builder.vector_ssa(
                        (VectorTermBinding("padding", "fill", "constant", (0,), (extra,), dtype_code),
                         VectorTermBinding("result", "indexed_move", "pad", ("src", "padding"), src_shape, dtype_code, result_shape=Slot.of(dst_shape), destination_index=placement)),
                        ((PortName("src"), raw_in),), output_bindings=((PortName("result"), PortName("output")),),
                        name=pad_id, family=OpFamilyId("tensor_materialization"),
                    )
                else:
                    zeros_in = builder.input("pad_zeros", (self.allocated_rows - self.full_rows, columns), dtype_code)
                    concat_call = op_domain_contracts.NativeCallDeclaration(
                        abi_id=Slot.of("ConcatD"), native_kinds=("ConcatD",),
                        outputs=(op_domain_contracts.TensorGeometry(PortName("output"), Slot.of(dtype_code), Slot.of(dst_shape)),),
                    )
                    (src_val,) = builder.native_vector(
                        ((PortName("src"), raw_in), (PortName("pad_zeros"), zeros_in)),
                        family=OpFamilyId("tensor_materialization"), native_call=Slot.of(concat_call), name=pad_id,
                    )
            else:
                src_val = builder.input("x", (self.allocated_rows, columns), dtype_code, producer=NodeId(dependency))
            sliced = builder.narrow(src_val, axis=0, start=0, length=self.local_rows)
            builder.materialize_view(sliced, name=prefix + suffix)
            emitted = builder.emit_logical_nodes(stage=stage, requests=requests)
            if padded:
                emitted_pad, emitted_view = emitted
                pad_fmt = Slot.of(op_enums.parse_numeric_format(element_dtype))
                prepared.append(replace(
                    emitted_pad, sharding=self._sharding(),
                    execution=self._execution(kernel="PadV3" if functional else "ConcatD", vector=True),
                    quant=op_contracts.OpQuantContract(input_format=pad_fmt, output_format=pad_fmt),
                    ports=replace(emitted_pad.ports, input_bindings=EMPTY_SLOT),
                ))
            else:
                (emitted_view,) = emitted
            return replace(
                emitted_view, semantic_kind="tensor_view",
                sharding=self._sharding(), execution=self._execution(),
                ports=replace(
                    emitted_view.ports, materialization=Slot.of("view"), input_bindings=EMPTY_SLOT,
                    materialized=EMPTY_SLOT, affine_realizations=emitted_view.ports.affine_realizations if padded else (),
                ),
            )

        activations = view_node(f".{self.caller}_input_view", input_id, width, dtype)
        logits = view_node(f".{self.caller}_logits_view", logits_id, experts, resolved_logits_dtype)
        return (*prepared, activations, logits)

    def finalize_logical(
        self, *, prefix: str, source: str, width: int, stage: int, layer: int,
        requests: tuple[str, ...], phase: str, dtype: str,
    ) -> tuple[LogicalOpNode, ...]:
        """Emit pure SSA TP allgather, optional rank copies + native barrier, and trim view."""
        local_bytes = self.local_rows * width * dtype_bytes(dtype)
        dtype_code = parse_dtype_code(dtype)
        role = ssa_logical_role(phase)
        builder = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=role, stage=stage, requests=requests)
        src_val = builder.input("x", (self.local_rows, width), dtype_code, producer=NodeId(source))
        gathered_val = builder.collective(
            src_val, kind="allgather", axis="tp", group_size=self.tp, dim=0, name=f"{self.caller}_tp_gather",
        )
        base_sharding = self._sharding(gathered=True)
        gather_sharding = replace(
            base_sharding, comm_axis=Slot.of(AxisName("tp_sp")),
            comm_group_size=Slot.of(self.tp), collective=Slot.of("allgather"),
        )
        use_rank_materialization = self.gather_output_materialization != "view" and bool(local_bytes)
        if use_rank_materialization:
            for rank in range(self.tp):
                rank_slice = builder.narrow(gathered_val, axis=0, start=rank * self.local_rows, length=self.local_rows)
                builder.materialize_view(rank_slice, name=f"{self.caller}_gather_copy{rank}")
        emitted = builder.emit_logical_nodes(stage=stage, requests=requests)
        gathered = replace(
            emitted[0], sharding=gather_sharding, execution=self._execution(),
            ports=replace(emitted[0].ports, input_bindings=EMPTY_SLOT),
        )
        if not use_rank_materialization:
            return self._trim_logical((gathered,), prefix, width, stage, layer, requests, phase, dtype)
        copies = tuple(
            replace(
                rank_node, sharding=base_sharding, execution=self._execution(vector=True),
                ports=replace(
                    rank_node.ports, input_bindings=EMPTY_SLOT, source_output=Slot.of(PortName("output")),
                    output_layout=Slot.of(op_domain_contracts.TensorLayoutDeclaration(shape=Slot.of((self.local_rows, width)), format="ND")),
                    tensor_outputs=tuple(
                        replace(out, layout=Slot.of(replace(out.layout.value, format="ND")) if out.layout.present else EMPTY_SLOT)
                        for out in rank_node.ports.tensor_outputs
                    ),
                    affine_realizations=tuple(replace(r, intent="dense_copy") for r in rank_node.ports.affine_realizations),
                ),
            )
            for rank_node in emitted[1:]
        )
        complete = LogicalOpNode(
            op_id=prefix + f".{self.caller}_gather_complete", semantic_kind="barrier", layer_idx=layer, role=role,
            logical_inputs=(), logical_outputs=(TensorSpec("output", (self.allocated_rows, width), dtype_code, 0),),
            data_deps=tuple(n.op_id for n in copies), control_deps=(), quant_role="barrier",
            sharding=base_sharding, execution=self._execution(), stage=stage, requests=requests,
        )
        return self._trim_logical((gathered, *copies, complete), prefix, width, stage, layer, requests, phase, dtype)

    def _trim_logical(
        self, nodes: tuple[LogicalOpNode, ...], prefix: str, width: int, stage: int, layer: int,
        requests: tuple[str, ...], phase: str, dtype: str,
    ) -> tuple[LogicalOpNode, ...]:
        if self.allocated_rows == self.full_rows:
            return nodes
        builder = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=ssa_logical_role(phase), stage=stage, requests=requests)
        src_val = builder.input("x", (self.allocated_rows, width), parse_dtype_code(dtype), producer=NodeId(nodes[-1].op_id))
        builder.materialize_view(builder.narrow(src_val, axis=0, start=0, length=self.full_rows), name=f"{self.caller}_output_trim")
        (emitted_trim,) = builder.emit_logical_nodes(stage=stage, requests=requests)
        trimmed = replace(
            emitted_trim, semantic_kind="tensor_view",
            sharding=self._sharding(gathered=True), execution=self._execution(),
            ports=replace(
                emitted_trim.ports, materialization=Slot.of("view"), input_bindings=EMPTY_SLOT, materialized=EMPTY_SLOT,
                affine_realizations=emitted_trim.ports.affine_realizations if nodes[-1].semantic_kind != "barrier" else (),
            ),
        )
        return (*nodes, trimmed)

    def expected_traffic(self, top_k: int) -> _MaskedSourceTraffic | None:
        return _MaskedSourceTraffic(self, top_k)


@dataclass(frozen=True, slots=True)
class _MaskedSourceTraffic:
    """Known source mask plus canonical expert-to-rank destination probabilities."""
    partition: _MoeTokenPartition
    top_k: int

    def _shares(self, ep: int) -> tuple[float, ...]:
        shares = self.partition.destination_rank_shares
        return shares if len(shares) == ep else (1.0 / float(ep),) * ep

    @property
    def basis(self) -> str:
        ep = self.partition.ep or self.partition.tp
        uniform = 1.0 / float(ep)
        return "uniform_peer_payload" if all(abs(s - uniform) <= _UNIFORM_SHARE_TOL for s in self._shares(ep)) else "probability_moments"

    @property
    def valid_local_tokens(self) -> int:
        return self.partition.valid_per_rank[0]

    def payload_matrix(self, row_bytes: float, *, reverse: bool = False) -> tuple[tuple[float, ...], ...]:
        p = self.partition
        ep = p.ep or p.tp
        shares = self._shares(ep)
        return tuple(
            tuple(
                0 if s == d else row_bytes * self.top_k * p.valid_per_rank[(d if reverse else s) % p.tp] * shares[s if reverse else d]
                for d in range(ep)
            )
            for s in range(ep)
        )

    def to_dict(self) -> Mapping[str, str | int | tuple[int, ...] | Mapping[str, str | tuple[int, ...]]]:
        return {
            "basis": self.basis, "valid_tokens_per_rank": self.partition.valid_per_rank,
            "allocated_tokens_per_rank": self.partition.local_rows, "source": SOURCE, "destination_expert_ids": "unobserved",
        }


def _canonical_logits_dtype(value: str) -> str:
    low = str(value or "").strip().lower()
    return _LOGITS_DTYPE_ALIASES.get(low, low)


def _destination_rank_shares(
    *, model: ModelSpec, plan: LayerPlan, parallel: ParallelSpec, runtime: Software,
) -> tuple[float, ...]:
    """Derive normalized per-EP-rank destination shares matching grouped compute placement."""
    ep = int(parallel.ep or parallel.tp)
    experts = int(plan.num_experts or 0)
    top_k = int(plan.top_k or 0)
    if ep < 1 or experts < 1 or top_k < 1:
        return ()
    rows_per_token, _ = RoutingPolicy(plan_slots=expert_slot_plan).expert_moments(model, plan, 1)
    total_mass = math.fsum(rows_per_token)
    if total_mass <= 0.0:
        return (1.0 / float(ep),) * ep
    runtime_routing = runtime.routing
    _, slot_routing = split_routing_features(runtime_routing)
    replace_parallel: _ReplaceParallel = replace
    slot_parallel = (
        parallel if int(parallel.ep or 0) >= 1
        else replace_parallel(parallel, cp=Slot.of(parallel.cp), ep=ep)
    )
    slot_plan = expert_slot_plan(plan, slot_parallel, routing=slot_routing)
    copies = slot_plan.copies_per_expert()
    rank_shares = [0.0] * ep
    for rank, expert_ids in enumerate(slot_plan.expert_ids_by_rank):
        for expert in expert_ids:
            count = copies.get(int(expert), 1)
            rank_shares[rank] += (float(rows_per_token[int(expert)]) / total_mass) / float(max(1, count))
    return tuple(rank_shares)


def select_token_partition(
    runtime: Software | None, *, parallel: ParallelSpec, plan: LayerPlan, model: ModelSpec,
    tokens: int, sequence_plan: SequenceParallelPlan | None = None, reduce_after_join: bool = False,
) -> _MoeTokenPartition | AllGatherTokenPartition | None:
    if runtime is None:
        return None
    kernels = runtime.kernels
    raw = kernels.get("moe_token_partition")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ModelingError("moe_token_partition_requires_explicit_ascend_tp_slice")
    kind = raw.get("kind")
    if kind == ALLGATHER_KIND:
        rows = raw.get("rows_per_rank")
        sp_active = sequence_plan is not None and sequence_plan.applies_to_moe
        group_size = parallel.ep if sp_active else parallel.dp
        if type(rows) is not int or rows < tokens or group_size < 1:
            raise ModelingError("allgather_caller_requires_allocated_source_rows")
        return AllGatherTokenPartition(
            tokens, rows * group_size, parallel.tp,
            axis="ep" if sp_active else "dp", group_size=group_size, rows_per_rank=rows,
            input_quant=allgather_input_quantization(model, plan) if sp_active else None,
        )
    if (kind not in {KIND, ALLTOALL_KIND}
            or set(raw) - {"kind", "gather_output_materialization", "padding", "layer_scopes",
                           "padding_implementation", "logits_dtype", "activation_tensor_rows", "activation_owners"}):
        raise ModelingError("moe_token_partition_requires_explicit_ascend_tp_slice")
    assert isinstance(kind, str)
    scopes = raw.get("layer_scopes")
    if scopes is not None:
        if not isinstance(scopes, (list, tuple)) or not scopes or any(s not in {"body", "draft"} for s in scopes):
            raise ModelingError("moe_token_partition_layer_scopes_require_body_or_draft")
        if plan.scope not in scopes:
            return None
    materialization = raw.get("gather_output_materialization", "view")
    if materialization not in {"view", "per_rank_copy"}:
        raise ModelingError("mc2_gather_output_materialization_requires_view_or_per_rank_copy")
    if parallel.tp < 2:
        return None
    if (parallel.ep < parallel.tp or parallel.ep % parallel.tp or parallel.etp != 1
            or (sequence_plan is not None and sequence_plan.applies_to_moe)
            or reduce_after_join or runtime.moe_recipe != "alltoall"):
        raise ModelingError("mc2_tp_slice_requires_dp1_ep_equals_tp_without_sequence_parallel")
    if kind == KIND and kernels.get("moe_transport"):
        raise ModelingError("mc2_tp_slice_disallows_separate_transport")
    padding, padding_implementation = raw.get("padding", "none"), raw.get("padding_implementation", "concat")
    if padding_implementation not in {"concat", "pad_v3"}:
        raise ModelingError("mc2_padding_implementation_requires_concat_or_pad_v3")
    if padding_implementation == "pad_v3" and (kind != KIND or padding != "right_to_tp"):
        raise ModelingError("pad_v3_requires_mc2_right_to_tp_padding")
    if padding not in {"none", "right_to_tp"}:
        raise ModelingError("mc2_tp_slice_padding_requires_none_or_right_to_tp")
    logits_dtype = raw.get("logits_dtype", "")
    if logits_dtype not in {"", "bf16", "float32"}:
        raise ModelingError("mc2_tp_slice_logits_dtype_requires_bf16_or_float32")
    activation_tensor_rows, activation_owners = raw.get("activation_tensor_rows", 0), raw.get("activation_owners", 0)
    for name, value in (("activation_tensor_rows", activation_tensor_rows), ("activation_owners", activation_owners)):
        if value not in (0, None) and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
            raise ModelingError(f"mc2_tp_slice_{name}_requires_positive_integer")
    if tokens < 0 or (tokens % parallel.tp and padding == "none"):
        raise ModelingError("mc2_tp_slice_requires_positive_tp_divisible_physical_rows")
    assert isinstance(materialization, str) and isinstance(padding, str)
    assert isinstance(padding_implementation, str) and isinstance(logits_dtype, str)
    local = (tokens + parallel.tp - 1) // parallel.tp
    producer_logits_dtype = _canonical_logits_dtype(plan.router_output_dtype or plan.router_dtype or model.activation_dtype)
    destination_rank_shares = _destination_rank_shares(model=model, plan=plan, parallel=parallel, runtime=runtime)
    return _MoeTokenPartition(
        tokens, local, parallel.tp, materialization, padding, kind, padding_implementation,
        ep=parallel.ep, logits_dtype=logits_dtype,
        activation_tensor_rows=activation_tensor_rows if isinstance(activation_tensor_rows, int) else 0,
        activation_owners=activation_owners if isinstance(activation_owners, int) else 0,
        producer_logits_dtype=producer_logits_dtype, destination_rank_shares=destination_rank_shares,
    )


def expert_bank_segments(bank_rows: Iterable[int], first: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Partition one destination bank in slot order at a complete row boundary."""
    remaining = int(first)
    main, tail = [], []
    for count in bank_rows:
        count = int(count)
        taken = min(count, max(0, remaining))
        main.append(taken)
        tail.append(count - taken)
        remaining -= taken
    return tuple(main), tuple(tail)

def _number(value: StackValue | None) -> float:
    if isinstance(value, (str, SupportsFloat, SupportsIndex)):
        return float(value)
    raise ModelingError("ep_alltoall_expected_numeric_option")


def _received_geometry(
    source: Mapping[str, StackValue | None], *, input_dtype: str, rows: int, width: int,
) -> op_domain_contracts.TensorGeometry:
    shape = source.get("shape", (rows, width))
    if not isinstance(shape, (tuple, list)) or tuple(shape) != (rows, width):
        raise ModelingError(f"ep_alltoall_activation_view_requires_matching_received_shape:{shape}!={(rows, width)}")
    version = source.get("state_version")
    src = source.get("producer")
    if source:
        dtype = source.get("dtype")
        if not isinstance(dtype, str) or not dtype:
            raise ModelingError("ep_alltoall_activation_view_requires_received_dtype")
    else:
        dtype = input_dtype
    port = PortName(str(source.get("output") or "output"))
    return op_domain_contracts.TensorGeometry(
        port, Slot.of(DTypeCode(canonical_format(dtype))), Slot.of((rows, width)),
        producer=Slot.of(NodeId(src)) if isinstance(src, str) and src else EMPTY_SLOT,
        producer_port=Slot.of(port) if isinstance(src, str) and src else EMPTY_SLOT,
        data_version=Slot.of(version) if isinstance(version, int) else EMPTY_SLOT,
    )


def _received_row_view_logical(
    up: LogicalOpNode, source: op_domain_contracts.TensorGeometry, dispatch_overlap_id: str, *,
    idx: int, start: int, stop: int, width: int,
) -> LogicalOpNode:
    rows = stop - start
    view_id = f"{up.op_id}.rows{start}_{stop}"
    dependencies = tuple(dict.fromkeys((*up.data_deps, dispatch_overlap_id) if idx == 1 else up.data_deps, False))
    layout = op_domain_contracts.TensorLayoutDeclaration(
        shape=Slot.of((rows, width)), strides=(width, 1),
        storage_shape=source.shape, offset=start * width,
    )
    dt_code = source.dtype.value
    out_geom = replace(source, shape=layout.shape, layout=Slot.of(layout))
    builder = LogicalGraphBuilder(layer_idx=up.layer_idx, role=up.role, stage=up.stage, requests=up.requests)
    src_val = builder.input("x", (rows, width), dt_code, producer=NodeId(dependencies[0]) if dependencies else None)
    builder.native_vector(
        ((PortName("x"), src_val),), family=OpFamilyId("tensor_view"), output_dtype=Slot.of(dt_code),
        extra_deps=tuple(NodeId(dep) for dep in dependencies[1:]), name=view_id,
    )
    (emitted,) = builder.emit_logical_nodes(stage=up.stage, requests=up.requests)
    fmt = Slot.of(op_enums.parse_numeric_format(dt_code.value))
    return replace(
        emitted, data_deps=dependencies,
        ports=op_contracts.OpPortContract(
            output_layout=Slot.of(layout), materialized=Slot.of(False),
            alias_of=source.producer, tensor_outputs=(out_geom,),
        ),
        quant=op_contracts.OpQuantContract(input_format=fmt, output_format=fmt),
        sharding=op_contracts.OpShardingContract(
            ep_alltoall_physical_row_start=Slot.of(start), ep_alltoall_physical_row_stop=Slot.of(stop),
        ),
        execution=op_execution_contracts.OpExecutionContract(
            lowering=op_execution_contracts.OpLoweringContract(semantic_family=Slot.of(OpFamilyId("tensor_view"))),
        ),
    )


def _scaled_weight_quant(
    quant: op_contracts.OpQuantContract, fraction: float, *, row_fraction: float = 1.0,
    output_elements: int = 0, ops_per_output: float | None = None,
) -> op_contracts.OpQuantContract:
    weight, scale, epilogue = quant.packed_weight_bytes, quant.weight_scale_bytes, quant.matrix_epilogue
    if epilogue.present:
        item = epilogue.value
        epilogue = Slot.of(replace(
            item, row_scale_bytes=item.row_scale_bytes * row_fraction,
            column_scale_bytes=item.column_scale_bytes * fraction,
            operations_per_output=ops_per_output if ops_per_output is not None and output_elements else item.operations_per_output,
        ))
    return replace(
        quant, matrix_epilogue=epilogue,
        packed_weight_bytes=Slot.of(round(weight.value * fraction)) if weight.present else EMPTY_SLOT,
        weight_scale_bytes=Slot.of(scale.value * fraction) if scale.present else EMPTY_SLOT,
    )


def _build_ep_alltoall_up_part_logical(
    up: LogicalOpNode, emitted: LogicalOpNode, idx: int, shape: tuple[int, int, int], frac: float, *,
    view_id: str, physical_start: int, physical_stop: int, first: int, m: int,
) -> LogicalOpNode:
    rows, n, _ = shape
    execution, moe = up.execution, up.execution.moe
    route = moe.routing_realization
    bank = route.value.per_expert_token_counts if route.present else ()
    segment_rows: tuple[int, ...] = ()
    weight_scale = 1.0
    if bank and sum(bank) == m:
        segment_rows = expert_bank_segments(bank, first)[idx]
        active_full = sum(bool(value) for value in bank)
        if active_full:
            weight_scale = sum(bool(value) for value in segment_rows) / active_full
    elif moe.expected_active_experts.value_or(0.0) > rows:
        weight_scale = rows / moe.expected_active_experts.value
    quant = _scaled_weight_quant(up.quant, weight_scale, row_fraction=frac, output_elements=rows * n)
    if quant.activation_scale_bytes.present:
        quant = replace(quant, activation_scale_bytes=Slot.of(quant.activation_scale_bytes.value * frac))
    if quant.activation_scale_shape.present and quant.activation_scale_shape.value:
        quant = replace(quant, activation_scale_shape=Slot.of((rows, *quant.activation_scale_shape.value[1:])))
    output_format = quant.output_format.text_or(fusion_regions.node_primary_dtype(up).value)
    weight = moe.routed_weight_read_bytes.value_or(float(up.quant.packed_weight_bytes.value_or(0))) * weight_scale
    write = rows * n * dtype_bytes(output_format)
    part_id = up.op_id if idx == 0 else up.op_id + "_overlap"
    port = up.ports.primary_output.value_or(PortName("output"))
    operands = execution.operands.value_or(OperandExecutionDeclaration())
    lowering = execution.lowering
    if segment_rows:
        lowering = replace(lowering, matrix_group_rows=segment_rows, matrix_groups=Slot.of(sum(bool(v) for v in segment_rows)))
    return replace(
        emitted, semantic_kind=up.semantic_kind, data_deps=(view_id,),
        source_boundary=up.source_boundary, semantics=up.semantics, provenance=up.provenance, quant=quant,
        sharding=replace(
            up.sharding, ep_alltoall_row_cut=Slot.of(op_domain_contracts.IntSpan(0, first)),
            ep_alltoall_physical_row_start=Slot.of(physical_start), ep_alltoall_physical_row_stop=Slot.of(physical_stop),
            ep_alltoall_weight_scale=Slot.of(weight_scale), ep_alltoall_overlap_branch=Slot.of(idx == 1),
            ep_alltoall_segment_expert_bank_rows=Slot.of(sum(segment_rows)) if segment_rows else EMPTY_SLOT,
        ),
        ports=replace(up.ports, activation_producer=Slot.of(NodeId(view_id)), tensor_outputs=(
            op_domain_contracts.TensorGeometry(port, Slot.of(DTypeCode(canonical_format(output_format))), Slot.of((rows, n)), storage_bytes=Slot.of(math.ceil(write))),
        )),
        execution=replace(
            execution, lowering=lowering, token_work=replace(execution.token_work, expected_rows=Slot.of(float(rows))),
            moe=replace(moe, routed_weight_read_bytes=Slot.of(weight)),
            operands=Slot.of(replace(operands, weight_bytes=Slot.of(weight))),
            memory=replace(execution.memory, memory_accesses=(op_domain_contracts.MemoryAccessDeclaration(f"moe.act:{part_id}", "write", write),)),
        ),
    )


def split_ep_alltoall_up_overlap_logical(
    up: LogicalOpNode, options: Mapping[str, StackValue | None], *, dispatch_overlap_id: str | None,
    allow_split: bool = True, active_rows: int | None = None,
    source_contract: Mapping[str, StackValue | None] | None = None,
    row_cut: tuple[int, int] | None = None, activation_id: str | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Split an SSA expert_up ``LogicalOpNode`` along integer transport row cuts."""
    del activation_id
    raw_overlap = options.get("overlap")
    overlap = _number(0.0 if raw_overlap is None else raw_overlap)
    mat = fusion_regions.node_matrix_shape(up)
    if not options.get("ep_alltoall") or overlap <= 0.0 or dispatch_overlap_id is None or len(mat) < _MATRIX_SHAPE_RANK:
        return (up,), up.op_id
    m, n, k = mat[-_MATRIX_SHAPE_RANK:]
    if not allow_split or m < 2 or up.execution.lowering.matrix_group_rows or up.execution.moe.moe_transport_kind.present:
        gated = replace(up, data_deps=tuple({dep: None for dep in (*up.data_deps, dispatch_overlap_id)}))
        return (gated,), gated.op_id
    declared_active = min(m, max(0, m if active_rows is None else active_rows))
    if declared_active < m or declared_active < 2:
        gated = replace(
            up, data_deps=tuple({dep: None for dep in (*up.data_deps, dispatch_overlap_id)}),
            execution=replace(up.execution, token_work=replace(up.execution.token_work, expected_rows=Slot.of(float(declared_active)))),
        )
        return (gated,), gated.op_id
    if row_cut is None:
        cut_rows: Callable[[int, float], tuple[int, int]] = overlap_row_cut
        first, second = cut_rows(m, overlap)
    else:
        first, second = int(row_cut[0]), int(row_cut[1])
        if first + second != m or first < 1 or second < 1:
            raise ModelingError(f"ep_alltoall_activation_row_cut_must_match_received_rows:{row_cut}!={(m, m)}")
    if first < 1 or second < 1:
        return (up,), up.op_id
    shapes, fracs = ((first, n, k), (second, n, k)), (first / float(m), second / float(m))
    in_dt = up.quant.input_format.text_or(up.logical_inputs[0].dtype.value if up.logical_inputs else fusion_regions.node_primary_dtype(up).value)
    source = _received_geometry(source_contract or {}, input_dtype=in_dt, rows=m, width=k)
    sb = LogicalGraphBuilder(layer_idx=up.layer_idx, role=up.role, stage=up.stage, requests=up.requests)
    sb.split_matrix(
        sb.input("x", (m, k), parse_dtype_code(canonical_format(in_dt))), weight_shape=(n, k), axis="row",
        cut=first, transpose_b=True, tile_alignment=_MATRIX_SHAPE_ALIGNMENT, name=up.op_id,
        accepts_strided=True, stream=up.stream, capture=up.capture,
    )
    emitted_parts = sb.emit_logical_nodes(stage=up.stage, requests=up.requests)
    result: list[LogicalOpNode] = []
    last_gate, offset = up.op_id, 0
    for idx, (emitted_part, shape, frac) in enumerate(zip(emitted_parts, shapes, fracs, strict=True)):
        stop = offset + shape[0]
        view = _received_row_view_logical(up, source, dispatch_overlap_id, idx=idx, start=offset, stop=stop, width=k)
        part = _build_ep_alltoall_up_part_logical(
            up, emitted_part, idx, shape, frac, view_id=view.op_id,
            physical_start=offset, physical_stop=stop, first=first, m=m,
        )
        result.extend((view, part))
        last_gate, offset = part.op_id, stop
    return tuple(result), last_gate


def split_ep_alltoall_down_overlap_logical(
    down: LogicalOpNode, options: Mapping[str, StackValue | None], *, has_combine: bool = True,
) -> tuple[tuple[LogicalOpNode, ...], str, str]:
    """Split an SSA expert_down ``LogicalOpNode`` along output columns N."""
    raw_overlap = options.get("overlap")
    overlap = _number(0.0 if raw_overlap is None else raw_overlap)
    mat = fusion_regions.node_matrix_shape(down)
    if not has_combine or not options.get("ep_alltoall") or overlap <= 0.0 or options.get("ep") == 1 or len(mat) < _MATRIX_SHAPE_RANK:
        return (down,), down.op_id, down.op_id
    m, n, k = mat[-_MATRIX_SHAPE_RANK:]
    n1, n2 = down_overlap_columns(n, overlap)
    if n < 2 or n1 < 1 or n2 < 1:
        return (down,), down.op_id, down.op_id
    fracs = (n1 / n, n2 / n)
    full_weight = down.execution.moe.routed_weight_read_bytes.value_or(float(down.quant.packed_weight_bytes.value_or(0)))
    in_dt = down.quant.input_format.text_or(down.logical_inputs[0].dtype.value if down.logical_inputs else fusion_regions.node_primary_dtype(down).value)
    db = LogicalGraphBuilder(layer_idx=down.layer_idx, role=down.role, stage=down.stage, requests=down.requests)
    db.split_matrix(
        db.input("x", (m, k), parse_dtype_code(canonical_format(in_dt))), weight_shape=(n, k), axis="col",
        cut=n1, transpose_b=True, tile_alignment=_MATRIX_SHAPE_ALIGNMENT, name=down.op_id,
        accepts_strided=True, stream=down.stream, capture=down.capture,
    )
    parts = tuple(
        replace(
            emitted, semantic_kind=down.semantic_kind, source_boundary=down.source_boundary,
            semantics=down.semantics, provenance=down.provenance,
            data_deps=(down.data_deps if idx == 0 else tuple({dep: None for dep in (*down.data_deps, down.op_id)})),
            sharding=replace(
                down.sharding, ep_alltoall_column_cut=Slot.of(op_domain_contracts.IntSpan(0, n1)),
                ep_alltoall_column_span=Slot.of(op_domain_contracts.IntSpan(0, n1) if idx == 0 else op_domain_contracts.IntSpan(n1, n)),
                ep_alltoall_weight_scale=Slot.of(float(frac)), ep_alltoall_overlap_branch=Slot.of(idx == 1),
            ),
            ports=replace(down.ports, activation_producer=Slot.of(NodeId("explicit_quantization")) if idx == 1 else down.ports.activation_producer),
            quant=_scaled_weight_quant(down.quant, frac),
            execution=replace(down.execution, moe=replace(down.execution.moe, routed_weight_read_bytes=Slot.of(full_weight * frac))),
        )
        for idx, (emitted, frac) in enumerate(zip(db.emit_logical_nodes(stage=down.stage, requests=down.requests), fracs, strict=True))
    )
    return parts, parts[0].op_id, parts[1].op_id
