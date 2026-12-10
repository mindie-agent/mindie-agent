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
from typing import (
    TYPE_CHECKING,
    Protocol,
    SupportsFloat,
    SupportsIndex,
)

from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.catalog.ops import barrier_op, vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, DTypeFlops, SymbolName
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    SequenceParallelDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    IntSpan,
    MemoryAccessDeclaration,
    MoeTransportGeometry,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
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
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.runtime_features import split_routing_features

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.sharding.sequence_parallel import SequenceParallelPlan
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.stack import StackPairs, StackValue

_PAD_V3_PADDING_SHAPE = (4,)  # One before/after pair for each of the two input axes.
_UNIFORM_SHARE_TOL = 1e-12
_MATRIX_SHAPE_ALIGNMENT = 16
_MATRIX_SHAPE_RANK = 3
_LOGITS_DTYPE_ALIASES = MappingProxyType({"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"})
_PREPARE_FINALIZE_SOURCE = SourceRef(
    repository="vllm-ascend",
    revision="175ef4d49c2072f9233619636f0309f4f88b4e2c",
    relative_path="vllm_ascend/ops/fused_moe/prepare_finalize.py",
    source_sha256="88560c839172f5b433753c796d17a5d41278204f33b2e9ca9d4b2af9ccbe16d8",
)
_ROUTED_EXPERTS_SOURCE = SourceRef(
    repository="vllm-ascend",
    revision=_PREPARE_FINALIZE_SOURCE.revision,
    relative_path="vllm_ascend/ops/fused_moe/routed_experts.py",
    source_sha256="c5d0bce5c8ef7ceebc0711d45d919a21dca7ea5c3a36822a60977a8120a67006",
)

SOURCE: Mapping[str, str | tuple[int, ...]] = MappingProxyType({
    "repository": _PREPARE_FINALIZE_SOURCE.repository,
    "revision": "8c30e4f491f73cba737a1dacc522894e437cdf3d",
    "path": _PREPARE_FINALIZE_SOURCE.relative_path,
    "prepare_lines": (291, 306), "finalize_lines": (196, 228, 316, 325),
    "routing_path": _ROUTED_EXPERTS_SOURCE.relative_path,
    "routing_lines": (656, 675, 713, 717),
    "scope": "independent_source_semantics; not_capture_binary_identity",
})
ALLTOALL_SOURCE: Mapping[str, str | tuple[int, ...]] = MappingProxyType({
    "repository": _PREPARE_FINALIZE_SOURCE.repository,
    "revision": _PREPARE_FINALIZE_SOURCE.revision,
    "path": _PREPARE_FINALIZE_SOURCE.relative_path,
    "sha256": _PREPARE_FINALIZE_SOURCE.source_sha256,
    "symbol": "PrepareAndFinalizeWithAll2All",
    "prepare_lines": (158, 180), "finalize_lines": (210, 225),
    "scope": "TP-divisible input; independent_source_semantics; not_capture_binary_identity",
})
PAD_V3_SOURCE: Mapping[str, str | tuple[int, ...]] = MappingProxyType({
    "repository": ALLTOALL_SOURCE["repository"],
    "revision": ALLTOALL_SOURCE["revision"],
    "path": ALLTOALL_SOURCE["path"],
    "sha256": ALLTOALL_SOURCE["sha256"],
    "symbol": "PrepareAndFinalizeWithMC2.prepare",
    "prepare_lines": (279, 294),
    "scope": "functional constant-zero padding; not_capture_binary_identity",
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
            "kind": self.kind, "full_rows": self.full_rows,
            "local_rows": self.local_rows, "source_local_rows": self.local_rows, "tp": self.tp,
            "routing_realization_token_scope": "replica_before_caller_tp_slice",
            "source_partitions": 1, "padding": self.padding,
            "allocated_rows": self.allocated_rows, "valid_rows": self.full_rows,
            **({"padding_implementation": self.padding_implementation}
               if self.padding_implementation != "concat" else {}),
            "valid_rows_per_rank": self.valid_per_rank,
            "gather_output_materialization": self.gather_output_materialization,
            "source": self.source,
            **({"activation_tensor_rows": self.activation_tensor_rows}
               if self.activation_tensor_rows else {}),
            **({"activation_owners": self.activation_owners}
               if self.activation_owners else {}),
        })),)

    def _execution(self, *, kernel: str = "", vector: bool = False) -> OpExecutionContract:
        return OpExecutionContract(
            lowering=OpLoweringContract(
                implementation=Slot.of(self.kind),
                native_kind=Slot.of(SymbolName(kernel)) if kernel else EMPTY_SLOT,
                invocation_class=Slot.of("vector") if vector else EMPTY_SLOT,
                source=Slot.of(DeclarationSource(
                    name=self.kind, repository=_PREPARE_FINALIZE_SOURCE.repository,
                    revision=_PREPARE_FINALIZE_SOURCE.revision,
                    path=_PREPARE_FINALIZE_SOURCE.relative_path, sha256=_PREPARE_FINALIZE_SOURCE.source_sha256,
                )),
            ),
            moe=OpMoeContract(
                moe_route=Slot.of(MoeTransportGeometry(
                    kind=Slot.of("mc2_tp_slice" if self.kind == KIND else "alltoall_tp_slice"),
                    role=Slot.of(self.caller), world_size=Slot.of(self.tp),
                    logical_rows=Slot.of(self.full_rows), physical_rows=Slot.of(self.allocated_rows),
                )),
            ),
            token_work=OpTokenWorkContract(token_aligned_rows=Slot.of(self.allocated_rows)),
        )

    def _sharding(self, *, gathered: bool = False) -> OpShardingContract:
        axis = Slot.of(AxisName("tp"))
        return OpShardingContract(
            group_axis=axis if gathered else EMPTY_SLOT,
            tp=Slot.of(self.tp), rank_owned_rows=Slot.of(self.local_rows),
            steps=Slot.of(self.tp - 1) if gathered else EMPTY_SLOT,
            sequence_parallel=Slot.of(SequenceParallelDeclaration(
                enabled=True, axis=axis, degree=Slot.of(self.tp), gathered=Slot.of(gathered),
            )),
        )

    def prepare(
        self, *, prefix: str, input_id: str, logits_id: str, width: int, experts: int,
        stage: int, layer: int, requests: tuple[str, ...], phase: str, dtype: str, logits_dtype: str,
    ) -> tuple[OpSpec, ...]:
        # Zero-copy TP views inherit the producer tensor's output format.
        # Padded paths emit an explicit cast op whenever target logits_dtype
        # differs from the producer's output format instead of silently retyping.
        producer_dt = _canonical_logits_dtype(self.producer_logits_dtype)
        target_logits_dtype = self.logits_dtype or logits_dtype
        target_dt = _canonical_logits_dtype(target_logits_dtype)
        if self.allocated_rows == self.full_rows:
            resolved_logits_dtype = self.producer_logits_dtype or logits_dtype
        else:
            resolved_logits_dtype = target_logits_dtype
        prepared = []
        if (
            self.allocated_rows != self.full_rows
            and producer_dt
            and target_dt
            and producer_dt != target_dt
        ):
            cast_id = prefix + f".{self.caller}_logits_cast"
            prepared.append(vector_op(
                op_id=cast_id, deps=(logits_id,), stage=stage, layer=layer,
                requests=requests, phase=phase, family="cast",
                recipe=f"{self.caller}_logits_cast", dtype=resolved_logits_dtype,
                elements=self.full_rows * experts, ops_per_element=1,
                shape=Slot.of((self.full_rows, experts)),
                read_bytes_override=Slot.of(self.full_rows * experts * dtype_bytes(producer_dt)),
                write_bytes_override=Slot.of(self.full_rows * experts * dtype_bytes(target_dt)),
                sharding=self._sharding(),
                execution=self._execution(vector=True),
                quant_contract=OpQuantContract(input_format=Slot.of(op_enums.parse_numeric_format(producer_dt)), output_format=Slot.of(op_enums.parse_numeric_format(target_dt))),
            ))
            logits_id = cast_id
        def view(suffix: str, dependency: str, columns: int, element_dtype: str) -> OpSpec:
            dtype_code = parse_dtype_code(element_dtype)
            padded = self.allocated_rows != self.full_rows
            builder = LogicalGraphBuilder(
                layer_idx=layer, role=ssa_logical_role(phase), stage=stage, requests=requests,
            )
            if padded:
                # Source revisions use either a persistent zero tensor or
                # functional padding. Only concatenation reads the zero rows;
                # functional padding zero-initializes the full allocation and
                # copies the valid slice inside one caller operator boundary.
                pad_id = prefix + suffix.replace("_view", "_pad")
                payload = self.allocated_rows * columns * dtype_bytes(element_dtype)
                functional = self.padding_implementation == "pad_v3"
                source_bytes = self.full_rows * columns * dtype_bytes(element_dtype)
                prepared.append(vector_op(
                    op_id=pad_id, deps=(dependency,), stage=stage, layer=layer,
                    requests=requests, phase=phase, family="tensor_materialization",
                    recipe="tensor_pad" if functional else "tensor_concat", dtype=element_dtype,
                    elements=self.allocated_rows * columns,
                    ops_per_element=0,
                    shape=Slot.of((self.allocated_rows, columns)),
                    read_bytes_override=Slot.of(source_bytes if functional else payload),
                    write_bytes_override=Slot.of(payload),
                    sharding=self._sharding(),
                    execution=self._execution(kernel="PadV3" if functional else "ConcatD", vector=True),
                    ports=OpPortContract(
                        input_shape=Slot.of((self.full_rows, columns)),
                        output_shape=Slot.of((self.allocated_rows, columns)),
                    ),
                ))
                dependency = pad_id
            src_val = builder.input("x", (self.allocated_rows, columns), dtype_code, producer=NodeId(dependency))
            sliced = builder.narrow(src_val, axis=0, start=0, length=self.local_rows)
            builder.materialize_view(sliced, name=prefix + suffix, recipe=f"{self.caller}_tp_token_view")
            (bridged_view,) = builder.emit_op_spec_bridge()
            return replace(
                bridged_view, phase=phase, family="tensor_view", dtype=element_dtype,
                sharding=self._sharding(), execution=self._execution(),
                ports=replace(
                    bridged_view.ports, materialization=Slot.of("view"), input_bindings=EMPTY_SLOT,
                    tensor_inputs=(), tensor_outputs=(), materialized=EMPTY_SLOT,
                    affine_realizations=bridged_view.ports.affine_realizations if padded else (),
                ),
            )
        activations = view(f".{self.caller}_input_view", input_id, width, dtype)
        logits = view(f".{self.caller}_logits_view", logits_id, experts, resolved_logits_dtype)
        return (*prepared, activations, logits)

    def finalize(
        self, *, prefix: str, source: str, width: int, stage: int, layer: int,
        requests: tuple[str, ...], phase: str, dtype: str,
    ) -> tuple[OpSpec, ...]:
        local_bytes = self.local_rows * width * dtype_bytes(dtype)
        dtype_code = parse_dtype_code(dtype)
        builder = LogicalGraphBuilder(
            prefix=prefix, layer_idx=layer, role=ssa_logical_role(phase), stage=stage, requests=requests,
        )
        src_val = builder.input("x", (self.local_rows, width), dtype_code, producer=NodeId(source))
        gathered_val = builder.collective(
            src_val, kind="allgather", axis="tp", group_size=self.tp, dim=0,
            name=f"{self.caller}_tp_gather", recipe="ring_allgather",
        )
        base_sharding = self._sharding(gathered=True)
        gather_sharding = replace(
            base_sharding, comm_axis=Slot.of(AxisName("tp_sp")), comm_group_size=Slot.of(self.tp),
        )
        use_rank_materialization = self.gather_output_materialization != "view" and bool(local_bytes)
        if use_rank_materialization:
            # Some callers materialize each gathered rank slice via affine dense_copy.
            for rank in range(self.tp):
                rank_slice = builder.narrow(
                    gathered_val, axis=0, start=rank * self.local_rows, length=self.local_rows,
                )
                builder.materialize_view(
                    rank_slice, name=f"{self.caller}_gather_copy{rank}", recipe="tensor_copy",
                )
        bridged = builder.emit_op_spec_bridge()
        bridged_gather = bridged[0]
        gathered = replace(
            bridged_gather, phase=phase, dtype=dtype,
            sharding=gather_sharding, execution=self._execution(),
            ports=replace(bridged_gather.ports, input_bindings=EMPTY_SLOT, tensor_inputs=(), tensor_outputs=()),
        )
        if not use_rank_materialization:
            return self._trim((gathered,), prefix, width, stage, layer, requests, phase, dtype)
        # Keep family="view", zero HBM/MTE bytes, and materialized=False so only
        # the affine dense_copy TensorMove transfers execute (zero double emission).
        copies = tuple(
            replace(
                bridged_rank_op, phase=phase, dtype=dtype,
                sharding=base_sharding, execution=self._execution(vector=True),
                ports=replace(
                    bridged_rank_op.ports, input_bindings=EMPTY_SLOT, tensor_inputs=(), tensor_outputs=(),
                    source_output=Slot.of(PortName("output")),
                    output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of((self.local_rows, width)), format="ND")),
                    affine_realizations=tuple(
                        replace(realization, intent="dense_copy")
                        for realization in bridged_rank_op.ports.affine_realizations
                    ),
                ),
            )
            for bridged_rank_op in bridged[1:]
        )
        complete = replace(barrier_op(
            op_id=prefix + f".{self.caller}_gather_complete", deps=tuple(op.op_id for op in copies),
            stage=stage, layer=layer, requests=requests, phase=phase,
            recipe=f"{self.caller}_gather_copies_complete", shape=(self.allocated_rows, width),
            sharding=base_sharding, execution=self._execution()), dtype=dtype)
        return self._trim((gathered, *copies, complete), prefix, width,
                          stage, layer, requests, phase, dtype)

    def _trim(
        self, ops: tuple[OpSpec, ...], prefix: str, width: int, stage: int, layer: int,
        requests: tuple[str, ...], phase: str, dtype: str,
    ) -> tuple[OpSpec, ...]:
        if self.allocated_rows == self.full_rows:
            return ops
        dtype_code = parse_dtype_code(dtype)
        builder = LogicalGraphBuilder(
            prefix=prefix, layer_idx=layer, role=ssa_logical_role(phase), stage=stage, requests=requests,
        )
        src_val = builder.input("x", (self.allocated_rows, width), dtype_code, producer=NodeId(ops[-1].op_id))
        sliced = builder.narrow(src_val, axis=0, start=0, length=self.full_rows)
        builder.materialize_view(
            sliced, name=f"{self.caller}_output_trim", recipe=f"{self.caller}_tp_output_view",
        )
        (bridged_trim,) = builder.emit_op_spec_bridge()
        trimmed = replace(
            bridged_trim, phase=phase, family="tensor_view", dtype=dtype,
            sharding=self._sharding(gathered=True), execution=self._execution(),
            ports=replace(
                bridged_trim.ports, materialization=Slot.of("view"), input_bindings=EMPTY_SLOT,
                tensor_inputs=(), tensor_outputs=(), materialized=EMPTY_SLOT,
                affine_realizations=bridged_trim.ports.affine_realizations if ops[-1].family != "barrier" else (),
            ),
        )
        return (*ops, trimmed)

    def expected_traffic(self, top_k: int) -> _MaskedSourceTraffic | None:
        return _MaskedSourceTraffic(self, top_k)


@dataclass(frozen=True, slots=True)
class _MaskedSourceTraffic:
    """Known source mask plus canonical expert-to-rank destination probabilities."""
    partition: _MoeTokenPartition
    top_k: int

    def _shares(self, ep: int) -> tuple[float, ...]:
        shares = self.partition.destination_rank_shares
        if len(shares) == ep:
            return shares
        return (1.0 / float(ep),) * ep

    @property
    def basis(self) -> str:
        p = self.partition
        ep = p.ep or p.tp
        shares = self._shares(ep)
        uniform = 1.0 / float(ep)
        if all(abs(share - uniform) <= _UNIFORM_SHARE_TOL for share in shares):
            return "uniform_peer_payload"
        return "probability_moments"

    @property
    def valid_local_tokens(self) -> int:
        return self.partition.valid_per_rank[0]

    def payload_matrix(self, row_bytes: float, *, reverse: bool = False) -> tuple[tuple[float, ...], ...]:
        p = self.partition
        ep = p.ep or p.tp
        shares = self._shares(ep)
        return tuple(
            tuple(
                0 if src == dst else (
                    row_bytes * self.top_k
                    * p.valid_per_rank[(dst if reverse else src) % p.tp]
                    * shares[src if reverse else dst]
                )
                for dst in range(ep)
            )
            for src in range(ep)
        )

    def to_dict(self) -> Mapping[str, str | int | tuple[int, ...] | Mapping[str, str | tuple[int, ...]]]:
        return {"basis": self.basis, "valid_tokens_per_rank": self.partition.valid_per_rank,
                "allocated_tokens_per_rank": self.partition.local_rows,
                "source": SOURCE, "destination_expert_ids": "unobserved"}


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
                           "padding_implementation", "logits_dtype",
                           "activation_tensor_rows", "activation_owners"}):
        raise ModelingError("moe_token_partition_requires_explicit_ascend_tp_slice")
    assert isinstance(kind, str)
    scopes = raw.get("layer_scopes")
    if scopes is not None:
        if (not isinstance(scopes, (list, tuple)) or not scopes
                or any(scope not in {"body", "draft"} for scope in scopes)):
            raise ModelingError("moe_token_partition_layer_scopes_require_body_or_draft")
        if plan.scope not in scopes:
            return None
    materialization = raw.get("gather_output_materialization", "view")
    if materialization not in {"view", "per_rank_copy"}:
        raise ModelingError("mc2_gather_output_materialization_requires_view_or_per_rank_copy")
    if parallel.tp < 2:
        # TP1 has no TP reconstruction; ordinary/observed code emits no gather.
        return None
    if (parallel.ep < parallel.tp or parallel.ep % parallel.tp
            or parallel.etp != 1
            or (sequence_plan is not None and sequence_plan.applies_to_moe) or reduce_after_join
            or runtime.moe_recipe != "alltoall"):
        raise ModelingError("mc2_tp_slice_requires_dp1_ep_equals_tp_without_sequence_parallel")
    if kind == KIND and kernels.get("moe_transport"):
        raise ModelingError("mc2_tp_slice_disallows_separate_transport")
    padding = raw.get("padding", "none")
    padding_implementation = raw.get("padding_implementation", "concat")
    if padding_implementation not in {"concat", "pad_v3"}:
        raise ModelingError("mc2_padding_implementation_requires_concat_or_pad_v3")
    if padding_implementation == "pad_v3" and (kind != KIND or padding != "right_to_tp"):
        raise ModelingError("pad_v3_requires_mc2_right_to_tp_padding")
    if padding not in {"none", "right_to_tp"}:
        raise ModelingError("mc2_tp_slice_padding_requires_none_or_right_to_tp")
    logits_dtype = raw.get("logits_dtype", "")
    if logits_dtype not in {"", "bf16", "float32"}:
        raise ModelingError("mc2_tp_slice_logits_dtype_requires_bf16_or_float32")
    activation_tensor_rows = raw.get("activation_tensor_rows", 0)
    activation_owners = raw.get("activation_owners", 0)
    for name, value in (("activation_tensor_rows", activation_tensor_rows),
                        ("activation_owners", activation_owners)):
        if value not in (0, None) and (not isinstance(value, int)
                                       or isinstance(value, bool) or value < 1):
            raise ModelingError(f"mc2_tp_slice_{name}_requires_positive_integer")
    if tokens < 0 or (tokens % parallel.tp and padding == "none"):
        raise ModelingError("mc2_tp_slice_requires_positive_tp_divisible_physical_rows")
    assert isinstance(materialization, str) and isinstance(padding, str)
    assert isinstance(padding_implementation, str) and isinstance(logits_dtype, str)
    local = (tokens + parallel.tp - 1) // parallel.tp
    producer_logits_dtype = _canonical_logits_dtype(
        plan.router_output_dtype
        or plan.router_dtype
        or model.activation_dtype
    )
    destination_rank_shares = _destination_rank_shares(
        model=model, plan=plan, parallel=parallel, runtime=runtime,
    )
    return _MoeTokenPartition(tokens, local, parallel.tp, materialization, padding, kind,
                          padding_implementation, ep=parallel.ep,
                          logits_dtype=logits_dtype,
                          activation_tensor_rows=activation_tensor_rows if isinstance(activation_tensor_rows, int) else 0,
                          activation_owners=activation_owners if isinstance(activation_owners, int) else 0,
                          producer_logits_dtype=producer_logits_dtype,
                          destination_rank_shares=destination_rank_shares)


def expert_bank_segments(bank_rows: Iterable[int], first: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Partition one destination bank in slot order at a complete row boundary.

    Both results keep the full bank length: a slot whose rows span the cut
    contributes to both segments, while an untouched slot stays zero.  This is
    the per-segment_rows expert bank handed to the selected Grouped program; it is
    not a global expert ledger and never reorders the local weight slot.
    """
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
) -> TensorGeometry:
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
    return TensorGeometry(
        port, Slot.of(DTypeCode(canonical_format(dtype))), Slot.of((rows, width)),
        producer=Slot.of(NodeId(src)) if isinstance(src, str) and src else EMPTY_SLOT,
        producer_port=Slot.of(port) if isinstance(src, str) and src else EMPTY_SLOT,
        data_version=Slot.of(version) if isinstance(version, int) else EMPTY_SLOT,
    )


def _received_row_view(
    up: OpSpec, source: TensorGeometry, dispatch_overlap_id: str, *,
    idx: int, start: int, stop: int, width: int,
) -> OpSpec:
    rows = stop - start
    view_id = f"{up.op_id}.rows{start}_{stop}"
    dependencies = (*up.deps, dispatch_overlap_id) if idx == 1 else up.deps
    layout = TensorLayoutDeclaration(
        shape=Slot.of((rows, width)), strides=(width, 1),
        storage_shape=source.shape, offset=start * width,
    )
    return vector_op(
        op_id=view_id, deps=tuple(dict.fromkeys(dependencies, False)), stage=up.stage, layer=up.layer,
        requests=up.requests, elements=0, ops_per_element=0, dtype=source.dtype.value.value, family="tensor_view",
        phase=up.phase, recipe="row_view", shape=Slot.of((rows, width)),
        read_bytes_override=Slot.of(0.0), write_bytes_override=Slot.of(0.0),
        ports=OpPortContract(
            output_layout=Slot.of(layout), materialized=Slot.of(False), alias_of=source.producer,
            tensor_outputs=(replace(source, shape=layout.shape, layout=Slot.of(layout)),),
        ),
        sharding=OpShardingContract(
            ep_alltoall_physical_row_start=Slot.of(start), ep_alltoall_physical_row_stop=Slot.of(stop),
        ),
    )


def _scaled_matrix_flops(op: OpSpec, fraction: float) -> tuple[DTypeFlops, ...]:
    entries = op.matrix_flops_typed or tuple(DTypeFlops(DTypeCode(dtype), amount) for dtype, amount in op.matrix_flops)
    return tuple(DTypeFlops(item.dtype, item.flops * fraction) for item in entries)


def _scaled_weight_quant(
    quant: OpQuantContract, fraction: float, *, row_fraction: float = 1.0,
    output_elements: int = 0, vector_ops: float = 0.0,
) -> OpQuantContract:
    weight = quant.packed_weight_bytes
    scale = quant.weight_scale_bytes
    epilogue = quant.matrix_epilogue
    if epilogue.present:
        item = epilogue.value
        epilogue = Slot.of(replace(
            item, row_scale_bytes=item.row_scale_bytes * row_fraction,
            column_scale_bytes=item.column_scale_bytes * fraction,
            operations_per_output=vector_ops / output_elements if output_elements else item.operations_per_output,
        ))
    return replace(
        quant, matrix_epilogue=epilogue,
        packed_weight_bytes=Slot.of(round(weight.value * fraction)) if weight.present else EMPTY_SLOT,
        weight_scale_bytes=Slot.of(scale.value * fraction) if scale.present else EMPTY_SLOT,
    )


def _build_ep_alltoall_up_part(
    up: OpSpec, idx: int, shape: tuple[int, int, int], frac: float, *,
    view_id: str, physical_start: int, physical_stop: int, first: int, m: int,
) -> OpSpec:
    rows, n, k = shape
    execution = up.execution
    moe = execution.moe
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

    vector = up.vector_ops * frac
    quant = _scaled_weight_quant(up.quant, weight_scale, row_fraction=frac, output_elements=rows * n, vector_ops=vector)
    activation_scale = quant.activation_scale_bytes
    activation_shape = quant.activation_scale_shape
    if activation_scale.present:
        quant = replace(quant, activation_scale_bytes=Slot.of(activation_scale.value * frac))
    if activation_shape.present and activation_shape.value:
        quant = replace(quant, activation_scale_shape=Slot.of((rows, *activation_shape.value[1:])))
    abi = up.precision_abi.value if up.precision_abi.present else None
    input_format = quant.input_format.text_or(abi.input_dtype if abi else up.dtype)
    output_format = quant.output_format.text_or(abi.output_dtype if abi else up.dtype)
    weight = moe.routed_weight_read_bytes.value_or(float(up.quant.packed_weight_bytes.value_or(0))) * weight_scale
    read = rows * k * dtype_bytes(input_format) + quant.activation_scale_bytes.value_or(0.0) + weight
    write = rows * n * dtype_bytes(output_format)
    part_id = up.op_id if idx == 0 else up.op_id + "_overlap"
    port = up.ports.primary_output.value_or(PortName("output"))
    operands = execution.operands.value_or(OperandExecutionDeclaration())
    lowering = execution.lowering
    if segment_rows:
        lowering = replace(lowering, matrix_group_rows=segment_rows, matrix_groups=Slot.of(sum(bool(value) for value in segment_rows)))
    return replace(
        up, op_id=part_id, deps=(view_id,), local_shape=shape,
        semantic_shape=shape if len(up.semantic_shape) == _MATRIX_SHAPE_RANK else up.semantic_shape,
        launch_shape=shape if len(up.launch_shape) == _MATRIX_SHAPE_RANK else up.launch_shape,
        padded_shape=tuple(math.ceil(v / _MATRIX_SHAPE_ALIGNMENT) * _MATRIX_SHAPE_ALIGNMENT for v in shape),
        flops=up.flops * frac, matrix_flops_typed=_scaled_matrix_flops(up, frac), quant=quant,
        sharding=replace(
            up.sharding, ep_alltoall_row_cut=Slot.of(IntSpan(0, first)),
            ep_alltoall_physical_row_start=Slot.of(physical_start), ep_alltoall_physical_row_stop=Slot.of(physical_stop),
            ep_alltoall_weight_scale=Slot.of(weight_scale), ep_alltoall_overlap_branch=Slot.of(idx == 1),
            ep_alltoall_segment_expert_bank_rows=Slot.of(sum(segment_rows)) if segment_rows else EMPTY_SLOT,
        ),
        ports=replace(up.ports, activation_producer=Slot.of(NodeId(view_id)), tensor_outputs=(
            TensorGeometry(port, Slot.of(DTypeCode(canonical_format(output_format))), Slot.of((rows, n)), storage_bytes=Slot.of(math.ceil(write))),
        )),
        execution=replace(
            execution, lowering=lowering,
            token_work=replace(execution.token_work, expected_rows=Slot.of(float(rows))),
            moe=replace(moe, routed_weight_read_bytes=Slot.of(weight)),
            operands=Slot.of(replace(operands, weight_bytes=Slot.of(weight))),
            memory=replace(execution.memory, memory_accesses=(MemoryAccessDeclaration(f"moe.act:{part_id}", "write", write),)),
        ),
        hbm_bytes=read + write, vector_ops=vector, mte2_bytes=read, mte3_bytes=write,
    )


def split_ep_alltoall_up_overlap(
    up: OpSpec, options: Mapping[str, StackValue | None], *, dispatch_overlap_id: str | None,
    allow_split: bool = True, active_rows: int | None = None,
    source_contract: Mapping[str, StackValue | None] | None = None,
    row_cut: tuple[int, int] | None = None, activation_id: str | None = None,
) -> tuple[tuple[OpSpec, ...], str]:
    """Split expert_up by the same integer rows the transport chunk uses."""
    overlap = _number(options.get("overlap", 0.0))
    if (not options.get("ep_alltoall") or overlap <= 0.0 or dispatch_overlap_id is None
            or len(up.local_shape) < _MATRIX_SHAPE_RANK):
        return (up,), up.op_id
    m, n, k = up.local_shape[-_MATRIX_SHAPE_RANK:]
    if (not allow_split or m < 2 or up.execution.lowering.matrix_group_rows
            or up.execution.moe.moe_transport_kind.present):
        gated = replace(up, deps=tuple({dep: None for dep in (*up.deps, dispatch_overlap_id)}))
        return (gated,), gated.op_id
    active_default = m if active_rows is None else active_rows
    del activation_id
    declared_active = active_default
    declared_active = min(m, max(0, declared_active))
    if declared_active < m or declared_active < 2:
        # A padded graph has physical rows that no active token reaches.  Do
        # not invent a second active interval for padding: keep one materialized
        # gate and make its conversion wait for both dispatch parts.
        gated = replace(up, deps=tuple({dep: None for dep in (*up.deps, dispatch_overlap_id)}))
        gated = replace(gated, execution=replace(
            gated.execution, token_work=replace(gated.execution.token_work, expected_rows=Slot.of(float(declared_active))),
        ))
        return (gated,), gated.op_id
    if row_cut is None:
        cut_rows: Callable[[int, float], tuple[int, int]] = overlap_row_cut
        first, second = cut_rows(m, overlap)
    else:
        first, second = int(row_cut[0]), int(row_cut[1])
        if first + second != m or first < 1 or second < 1:
            raise ModelingError(
                "ep_alltoall_activation_row_cut_must_match_received_rows:"
                f"{row_cut}!={(m, m)}")
    if first < 1 or second < 1:
        return (up,), up.op_id
    shapes = ((first, n, k), (second, n, k))
    fracs = (first / float(m), second / float(m))
    precision = up.precision_abi.value if up.precision_abi.present else None
    input_dtype = up.quant.input_format.text_or(precision.input_dtype if precision else up.dtype)
    source = _received_geometry(source_contract or {}, input_dtype=input_dtype, rows=m, width=k)
    result: list[OpSpec] = []
    last_gate = up.op_id
    offset = 0
    for idx, (shape, frac) in enumerate(zip(shapes, fracs, strict=True)):
        physical_start = offset
        physical_stop = physical_start + shape[0]
        view = _received_row_view(up, source, dispatch_overlap_id, idx=idx, start=physical_start, stop=physical_stop, width=k)
        part = _build_ep_alltoall_up_part(
            up, idx, shape, frac, view_id=view.op_id,
            physical_start=physical_start, physical_stop=physical_stop, first=first, m=m,
        )
        result.extend((view, part))
        last_gate = part.op_id
        offset = physical_stop
    return tuple(result), last_gate


def split_ep_alltoall_down_overlap(
    down: OpSpec, options: Mapping[str, StackValue | None], *, has_combine: bool = True,
) -> tuple[tuple[OpSpec, ...], str, str]:
    """Split expert_down along output columns N so combine_overlap sends complete outputs."""
    overlap = _number(options.get("overlap", 0.0))
    if (not has_combine or not options.get("ep_alltoall") or overlap <= 0.0
            or options.get("ep") == 1 or len(down.local_shape) < _MATRIX_SHAPE_RANK):
        return (down,), down.op_id, down.op_id
    m, n, k = down.local_shape[-_MATRIX_SHAPE_RANK:]
    n1, n2 = down_overlap_columns(n, overlap)
    if n < 2 or n1 < 1 or n2 < 1:
        return (down,), down.op_id, down.op_id
    shapes = ((m, n1, k), (m, n2, k))
    fracs = (n1 / n, n2 / n)
    full_weight_bytes = down.execution.moe.routed_weight_read_bytes.value_or(
        float(down.quant.packed_weight_bytes.value_or(0))
    )
    full_act_read_bytes = max(0.0, float(down.mte2_bytes) - full_weight_bytes)
    parts = []
    for idx, (shape, frac) in enumerate(zip(shapes, fracs, strict=True)):
        # Column-splitting along N splits weights and outputs, while each chunk
        # reads the full activation rows (reuse is governed by L2 residency).
        part_mte2 = full_weight_bytes * frac + full_act_read_bytes
        part_mte3 = float(down.mte3_bytes) * frac
        parts.append(replace(
            down,
            op_id=down.op_id if idx == 0 else down.op_id + "_overlap",
            recipe=down.recipe,
            deps=(down.deps if idx == 0
                  else tuple({dep: None for dep in (*down.deps, down.op_id)})),
            local_shape=shape,
            semantic_shape=shape if len(down.semantic_shape) == _MATRIX_SHAPE_RANK else down.semantic_shape,
            launch_shape=shape if len(down.launch_shape) == _MATRIX_SHAPE_RANK else down.launch_shape,
            padded_shape=tuple(math.ceil(v / _MATRIX_SHAPE_ALIGNMENT) * _MATRIX_SHAPE_ALIGNMENT
                               for v in shape),
            flops=down.flops * frac,
            matrix_flops_typed=_scaled_matrix_flops(down, frac),
            sharding=replace(
                down.sharding, ep_alltoall_column_cut=Slot.of(IntSpan(0, n1)),
                ep_alltoall_column_span=Slot.of(IntSpan(0, n1) if idx == 0 else IntSpan(n1, n)),
                ep_alltoall_weight_scale=Slot.of(float(frac)), ep_alltoall_overlap_branch=Slot.of(idx == 1),
            ),
            ports=replace(
                down.ports,
                activation_producer=Slot.of(NodeId("explicit_quantization")) if idx == 1 else down.ports.activation_producer,
            ),
            quant=_scaled_weight_quant(down.quant, frac),
            execution=replace(
                down.execution, moe=replace(
                    down.execution.moe, routed_weight_read_bytes=Slot.of(full_weight_bytes * frac),
                ),
            ),
            hbm_bytes=part_mte2 + part_mte3,
            vector_ops=down.vector_ops * frac,
            mte2_bytes=part_mte2,
            mte3_bytes=part_mte3,
        ))
    return (parts[0], parts[1]), parts[0].op_id, parts[1].op_id
