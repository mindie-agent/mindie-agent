# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind the attention and indexer leaves for the shared serving Engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, load_cann_abi_snapshot
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env, resolve_runtime_env_semantics
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering import (
    _communication_group,
    _compile_rank,
    _kernel_spec,
    _matrix_precision,
    _rank_inputs,
    logical_nodes,
    validate_standalone_leaf_family,
)
from mindie_agent.sim.hub.quant_resolver import resolve_checkpoint_quant
from mindie_agent.sim.ir.bindings import (
    CacheDtypeBinding,
    LayerQuantBinding,
    ResolvedAbiCapability,
    ResolvedCheckpointQuant,
    parse_dtype_code,
)
from mindie_agent.sim.ir.hub_contracts import StackBindingPolicy
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    LeafKernelSpec,
    MoeRoutingKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    ParallelTopology,
    SpeculativeContract,
)
from mindie_agent.sim.ir.op_enums import parse_kernel_family
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction.engine import Engine, Event
from mindie_agent.sim.prediction.frontend.shared_expert_builders import (
    shared_swiglu_replay_inputs,
    swiglu_boundary,
)
from mindie_agent.sim.prediction.mechanism import Geometry, OperatorPlan
from mindie_agent.sim.prediction.program.binding import Recipe, RecipeContext
from mindie_agent.sim.prediction.program.recipes import (
    ExecutionPrograms,
    RecipeBinding,
    uses_leaf_program,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    LeafResourceBinding,
    LoweredLeafProgram,
    lower_leaf_program,
)
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import OpSpec, Work, operator_choice
from mindie_agent.sim.schema.step import RankOps
from mindie_agent.sim.schema.workload import RequestView, commit_tokens_for_view

if TYPE_CHECKING:
    from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan, StepPhase
    from mindie_agent.sim.prediction.evaluation import ExecutionProgramSelection
    from mindie_agent.sim.prediction.program.stages import Program
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware


class _LeafReplayEnvironment(Protocol):
    @property
    def machine(self) -> Hardware: ...

    @property
    def runtime(self) -> Software: ...


@dataclass(frozen=True, slots=True)
class _ReplayLeafProgram:
    lowered: LoweredLeafProgram
    resources: Mapping[str, str]
    pools: Mapping[str, str]
    link_bytes_by_resource: Mapping[str, float]

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        rows = dict(self.resources)
        # The serving Engine namespaces the two PD pools separately.
        hbm = rows["hbm"]
        for bus in self.lowered.buses:
            renamed = replace(
                bus, row_r=f"{hbm}:{bus.row_r}", row_w=f"{hbm}:{bus.row_w}",
                ctr_r=f"{hbm}:{bus.ctr_r}", ctr_w=f"{hbm}:{bus.ctr_w}",
            )
            if renamed.row_r not in engine.resources:
                engine.add_hbm_bus(renamed)
            rows.update(((bus.row_r, renamed.row_r), (bus.row_w, renamed.row_w)))
        bound = self.lowered.bind_rank(LeafResourceBinding(
            engine.resources, rows, self.pools, self.link_bytes_by_resource,
            self.lowered.source.total_work.hccl_bytes,
        ))
        return bound.start(engine, name, ready, owner=owner)


def _isolate_for_replay(op: OpSpec) -> OpSpec:
    """Strip graph-local producer links so single-op replay lowers standalone."""
    ports = op.ports
    if ports.affine_realizations:
        ports = replace(ports, affine_realizations=())
    if any(port.producer.present for port in ports.tensor_inputs):
        ports = replace(ports, tensor_inputs=tuple(
            replace(port, producer=EMPTY_SLOT, producer_port=EMPTY_SLOT)
            if port.producer.present else port
            for port in ports.tensor_inputs
        ))
    execution = op.execution
    native = execution.lowering.native_implementation
    if native.present and any(port.producer.present for port in native.value.inputs):
        stripped = tuple(
            replace(port, producer=EMPTY_SLOT, producer_port=EMPTY_SLOT)
            if port.producer.present else port
            for port in native.value.inputs
        )
        execution = replace(execution, lowering=replace(
            execution.lowering, native_implementation=Slot.of(replace(native.value, inputs=stripped)),
        ))
    return replace(op, deps=(), ports=ports, execution=execution)


class LeafReplayPrograms:
    """Reuse Track A physical programs inside legacy shared-Engine submission."""

    def __init__(self, programs: ExecutionProgramSelection, case: _LeafReplayEnvironment, *,
                 feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT) -> None:
        self.programs = programs
        self.case = case
        self.model_case = Slot.of(case) if isinstance(case, Case) else EMPTY_SLOT
        self.feature_plan = feature_plan
        runtime_env = resolve_runtime_env_semantics(case.runtime, case.machine.arch_family)
        self.hw = resolve_hardware_env(
            case.machine, usable_hbm_ratio=case.runtime.gpu_memory_utilization, runtime_env=Slot.of(runtime_env),
        )
        self.quant = Slot.of(resolve_checkpoint_quant(
            case.model, hw=Slot.of(self.hw), parallel=case.runtime.parallel,
            kv_block_size_tokens=Slot.of(case.runtime.kv_block_size),
        )) if isinstance(case, Case) else EMPTY_SLOT
        self.registry = DefaultLeafFamilyRegistry()
        self.snapshot = load_cann_abi_snapshot(
            self.hw.soc_arch, runtime_env.cann_version, installed_providers=runtime_env.installed_providers,
        )
        parallel = case.runtime.parallel
        self.topology = Topology(case.machine, parallel)
        self.parallel = ParallelTopology(
            parallel.tp, parallel.dp, parallel.ep, parallel.pp, False,
            parallel.pcp, parallel.dcp, cp_plan=parallel.cp_plan,
        )
        self.resolver = DefaultAbiCapabilityResolver()

    @property
    def program_book(self) -> ExecutionPrograms:
        if not isinstance(self.programs, ExecutionPrograms):
            raise TypeError("recipe overlays require an execution program book")
        return self.programs

    @property
    def recipes(self) -> dict[str, RecipeBinding]:
        return self.programs.recipes

    @recipes.setter
    def recipes(self, recipes: dict[str, RecipeBinding]) -> None:
        self.program_book.recipes = recipes

    @property
    def families(self) -> dict[str, RecipeBinding]:
        return self.programs.families

    @property
    def default(self) -> RecipeBinding | None:
        return self.programs.default

    def _owns(self, op: OpSpec) -> bool:
        return uses_leaf_program(op) and op.source_boundary != "call" and op.recipe not in self.recipes

    def select(self, op: OpSpec, /) -> RecipeBinding:
        if self._owns(op):
            return self
        return self.programs.select(op)

    def expand(self, ops: tuple[OpSpec, ...], /) -> tuple[OpSpec, ...]:
        if not any(self._owns(op) for op in ops):
            return self.programs.expand(ops)
        return tuple(item for op in ops for item in
            ((op,) if self._owns(op) else self.programs.expand((op,)))
        )

    def _speculative(
        self, op: OpSpec, requests: tuple[RequestView, ...],
    ) -> SpeculativeContract:
        recurrent = op.execution.recurrent
        recover = recurrent.recover_ssm.value_or(recurrent.state_contract.text_or("") in {"commit", "commit_boundary"})
        if not recover:
            return SpeculativeContract("none", 0, 0.0)
        runtime = self.case.runtime
        method: str
        if self.feature_plan.present:
            method = self.feature_plan.value.speculative.method
        else:
            draft_mode = declared_field(runtime.metadata, "draft_mode").value_or("mtp")
            if draft_mode is None or draft_mode is JsonNull.NULL:
                draft_mode = "mtp"
            if not isinstance(draft_mode, str):
                raise ModelingError("operator_text_expected:draft_mode")
            declared = declared_field(runtime.metadata, "spec_method").value_or(draft_mode)
            declared_method = draft_mode if declared is None or declared is JsonNull.NULL else declared
            if not isinstance(declared_method, str):
                raise ModelingError("operator_text_expected:spec_method")
            method = declared_method
        method = {"none": "mtp", "ngram_gpu": "ngram"}.get(method, method)
        verify = tuple(view for view in requests if view.phase == "decode" and not view.padding and view.q_len > 1)
        widths = op.execution.attention.sequence_tokens or tuple(
            view.q_len for view in verify
        )
        count = max(resolve_speculative_proposals(runtime), max(widths, default=1) - 1)
        accepted = min(1 + count, float(runtime.mtp_acceptance_length.value_or(0.0)))
        if verify and all(view.draft_acceptance_resolved or view.draft_advanced_tokens for view in verify):
            accepted = sum(commit_tokens_for_view(view) for view in verify) / len(verify)
        cache_mode = declared_field(runtime.metadata, "mamba_cache_mode").value_or("")
        if cache_mode is not None and cache_mode is not JsonNull.NULL and not isinstance(cache_mode, str):
            raise ModelingError("operator_text_expected:mamba_cache_mode")
        kernels = op.execution.kernels
        if kernels.present and (spec := kernels.value.recurrent).present and spec.value.recover_ssm.present:
            aligned = spec.value.recover_ssm.value.align_mode == "mrv2_aligned"
        else:
            aligned = cache_mode == "align"
        return SpeculativeContract(
            operator_choice(method, ("mtp", "eagle3", "dflash", "dspark", "ngram", "dflash2", "draft_model")),
            count, accepted, mrv2_aligned_ssm_copy=aligned,
        )

    def _declared_kernel(self, op: OpSpec) -> LeafKernelSpec | None:
        kernels = op.execution.kernels
        if kernels.present:
            declarations = kernels.value
            recurrent = EMPTY_SLOT if op.family in {"state_gather", "state_scatter"} else declarations.recurrent
            for entry in (recurrent, declarations.sparse_indexer, declarations.routing,
                          declarations.hyper_connection, declarations.diffusion):
                if entry.present:
                    return entry.value
        transport = op.execution.transport
        if transport.present and transport.value.moe_dispatch.present:
            return transport.value.moe_dispatch.value
        return None

    def _physical(self, op: OpSpec, geometry: Geometry) -> PhysicalKernelOp:
        phase: StepPhase = "prefill" if op.phase == "prefill" else "decode"
        requests: tuple[RequestView, ...] = geometry.requests
        policy = StackBindingPolicy(self.case.runtime.stack_impl, phase, "colocated")
        spec = self._declared_kernel(op)
        if self.model_case.present:
            checkpoint = self.quant.value
        else:
            dtype_code = parse_dtype_code(op.dtype)
            dtype_text = dtype_code.value
            standalone_quant = LayerQuantBinding(
                op.layer, dtype_text, dtype_text, dtype_text, dtype_text, dtype_code, "stack_default",
            )
            cache = CacheDtypeBinding(dtype_code, EMPTY_SLOT, EMPTY_SLOT, "", "", False, "ND", "none")
            checkpoint = ResolvedCheckpointQuant("", EMPTY_SLOT, (standalone_quant,), cache)
        graph = LogicalModelGraph(
            checkpoint.model_id, checkpoint, self.parallel, phase, policy.role,
            len(op.requests), 0, 0, self._speculative(op, requests), (),
        )
        # Replay owns timing for producer events. Bind this occurrence with its
        # declared operands and without placing its producers in the rank plan.
        isolated = _isolate_for_replay(op)
        use_model_compile = (
            spec is None
            and self.model_case.present
            and op.family != "sampling"
            and op.recipe != "route_normalize"
        )
        if spec is None and not use_model_compile:
            validate_standalone_leaf_family(op)
        nodes = tuple(logical_nodes((isolated,), phase, checkpoint.cache_state_abi))
        if use_model_compile:
            entry = RankOps(geometry.replica, (isolated,))
            prepared = _rank_inputs(entry)
            if swiglu_boundary(op) == Slot.of("shared_dequant"):
                affine = replace(prepared.affine, inputs={op.op_id: shared_swiglu_replay_inputs(op)})
                prepared = replace(prepared, affine=affine)
            physical, = _compile_rank(
                entry, nodes, self.hw, policy, self.snapshot, self.resolver, graph,
                self.topology, self.feature_plan, self.model_case.value, requests,
                prepared=prepared, prepared_replica=geometry.replica,
            )
            if geometry.rank is not None:
                physical = replace(physical, occurrence_key=(geometry.replica, op.stage, geometry.rank, op.op_id))
            return leaf_occurrence(physical, self.registry)

        node, = nodes
        quant = next((entry for entry in checkpoint.layer_bindings if entry.layer_idx == op.layer), None)
        if quant is None:
            dtype_code = parse_dtype_code(op.dtype)
            dtype_text = dtype_code.value
            quant = LayerQuantBinding(
                op.layer, dtype_text, dtype_text, dtype_text, dtype_text, dtype_code, "stack_default",
            )
        if op.family == "sampling" or op.recipe == "route_normalize":
            implementation = "declared_sampling" if op.family == "sampling" else "route_normalize"
            abi = ResolvedAbiCapability(
                implementation, implementation, True, EMPTY_SLOT,
                "ascendc", "auto_default", EMPTY_SLOT, abi_verification_basis="caller_unverified",
            )
        else:
            abi = self.resolver.resolve_abi(
                logical_op=node, hw=self.hw, cann_abi_snapshot=self.snapshot,
                stack_policy=policy, quant_binding=quant, requested_layout=op.layout,
                feature_plan=self.feature_plan,
            )
        if spec is None:
            spec = _kernel_spec(isolated, graph, abi, (), requests=requests, feature_plan=self.feature_plan)
        if isinstance(spec, MoeRoutingKernelSpec) and not spec.num_experts and self.model_case.present:
            layers = self.model_case.value.model.layer_plans
            if 0 <= op.layer < len(layers):
                layer = layers[op.layer]
                spec = replace(spec, num_experts=layer.num_experts, top_k=layer.top_k or spec.top_k)
        rank = geometry.rank if geometry.rank is not None else self.case.machine.dies[0].rank
        comm_group = (_communication_group(self.topology, geometry.replica, op, self.hw, owner_rank=rank)
                      if op.family == "mc2_protocol" or op.recipe == "megamoe_arch35" else EMPTY_SLOT)
        matrix_work = tuple((item.dtype.value, item.flops) for item in op.matrix_flops_typed) or op.matrix_flops
        fixpipe = op.quant.fixpipe_bytes.value_or(0.0)
        return leaf_occurrence(PhysicalKernelOp(
            (geometry.replica, op.stage, rank, op.op_id), (op.op_id,), parse_kernel_family(op.family), abi,
            (), (), spec, 0, comm_group, 0, "eager", (), (),
            declared_work=ResourceWorkTerms(
                aic_flops=tuple((_matrix_precision(dtype), work) for dtype, work in matrix_work if work),
                aiv_ops=op.vector_ops, hbm_read_bytes=op.mte2_bytes,
                mte3_bytes=op.mte3_bytes, fixpipe_bytes=fixpipe,
                hbm_write_bytes=op.mte3_bytes + fixpipe, hccl_bytes=op.link_bytes,
            ),
        ), self.registry)

    def prepare(self, op: OpSpec, geometry: Geometry, /) -> tuple[OpSpec, Recipe]:
        if not self._owns(op):
            return self.programs.prepare(op, geometry)
        physical = self._physical(op, geometry)
        leaf = self.registry.lookup(physical).kernel.build_program(physical, self.hw)
        service = leaf.bind_vector_service(dict(self.hw.vector_peaks_tflops))
        lowered = lower_leaf_program(service, self.hw)

        def build(context: RecipeContext) -> _ReplayLeafProgram:
            links = {name: amount for name, amount in context.work.items()
                     if name.startswith("link:") or ":link:" in name}
            return _ReplayLeafProgram(lowered, context.resource_names, context.pool_names, links)

        return op, OperatorPlan(Work.from_op(op), build)

    def lower(self, context: RecipeContext) -> Program:
        if not isinstance(context.op, OpSpec):
            raise TypeError("leaf replay requires an operator declaration")
        requests: tuple[RequestView, ...] = context.requests
        _, plan = self.prepare(context.op, Geometry(context.core_count, requests=requests))
        return plan.lower(context)
