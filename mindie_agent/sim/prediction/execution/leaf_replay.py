# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind attention and indexer leaves for the shared serving Engine via pure SSA cores."""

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
    build_kernel_spec,
    communication_group,
    compile_rank,
    prepare_rank_inputs,
    project_logical_nodes,
    validate_standalone_leaf_family,
)
from mindie_agent.sim.hub.lowering.ssa_ops import (
    shared_swiglu_replay_inputs_logical,
    swiglu_boundary_logical,
)
from mindie_agent.sim.hub.quant_resolver import resolve_checkpoint_quant
from mindie_agent.sim.ir.bindings import (
    CacheDtypeBinding,
    LayerQuantBinding,
    ResolvedAbiCapability,
    ResolvedCheckpointQuant,
)
from mindie_agent.sim.ir.hub_contracts import StackBindingPolicy
from mindie_agent.sim.ir.leaf_specs import (
    LeafKernelSpec,
    MoeRoutingKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    ParallelTopology,
    SpeculativeContract,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_enums import parse_kernel_family
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.engine import Engine, Event
from mindie_agent.sim.prediction.fusion_regions import node_primary_dtype
from mindie_agent.sim.prediction.mechanism import Geometry, OperatorPlan
from mindie_agent.sim.prediction.physical_recipe_base import work_from_op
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
from mindie_agent.sim.prediction.values.contracts import LoweringValue
from mindie_agent.sim.prediction.values.typed import typed_value
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.workload import RequestView, commit_tokens_for_view

if TYPE_CHECKING:
    from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan, StepPhase
    from mindie_agent.sim.prediction.evaluation import ExecutionProgramSelection
    from mindie_agent.sim.prediction.program.stages import Program
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.runtime_contracts import Software

_ROUTE_NORMALIZE_ROLE = Slot.of("route_normalize")
_SHARED_DEQUANT = Slot.of("shared_dequant")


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


def isolate_for_replay_logical(node: LogicalOpNode) -> LogicalOpNode:
    """Strip graph-local producer links from one SSA ``LogicalOpNode`` for standalone replay."""
    ports = node.ports
    if ports.input_bindings.present and swiglu_boundary_logical(node) != _SHARED_DEQUANT:
        ports = replace(ports, input_bindings=EMPTY_SLOT)
    if ports.affine_realizations:
        ports = replace(ports, affine_realizations=())
    if any(port.producer.present for port in ports.tensor_inputs):
        ports = replace(ports, tensor_inputs=tuple(
            replace(port, producer=EMPTY_SLOT, producer_port=EMPTY_SLOT)
            if port.producer.present else port
            for port in ports.tensor_inputs
        ))
    execution = node.execution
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
    return replace(node, data_deps=(), control_deps=(), input_producers=(), ports=ports, execution=execution)


def _replay_input(node: LogicalOpNode, port: TensorGeometry) -> LoweringValue:
    """Bind a graph-local edge as an external SSA input with its declared view."""
    layout = port.layout.value_or(TensorLayoutDeclaration())
    if not port.dtype.present or not (port.shape.present or layout.shape.present):
        raise ModelingError(f"isolated_replay_input_geometry_required:{node.op_id}:{port.port.value}")
    shape = layout.shape.value_or(port.shape.value_or(()))
    return typed_value(
        producer="", output=port.port.value, role="input", source=f"{node.op_id}:{port.port.value}",
        dtype=port.dtype.value.value, shape=shape, storage_shape=layout.storage_shape.value_or(shape),
        strides=layout.strides or None, offset=layout.offset, layout_name=layout.format,
        declared_bytes=port.storage_bytes.value if port.storage_bytes.present else None,
        consumer_field=port.port.value,
    )


def speculative_contract_logical(
    node: LogicalOpNode, requests: tuple[RequestView, ...], *,
    runtime: Software, feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT,
) -> SpeculativeContract:
    """Derive ``SpeculativeContract`` purely from an SSA ``LogicalOpNode`` and runtime state."""
    recurrent = node.execution.recurrent
    recover = recurrent.recover_ssm.value_or(recurrent.state_contract.text_or("") in {"commit", "commit_boundary"})
    if not recover:
        return SpeculativeContract("none", 0, 0.0)
    method: str
    if feature_plan.present:
        method = feature_plan.value.speculative.method
    else:
        spec_in = runtime.speculative_input
        draft_mode = spec_in.draft_mode or "mtp"
        method = spec_in.spec_method or draft_mode
    match method:
        case "none":
            method = "mtp"
        case "ngram_gpu":
            method = "ngram"
    verify = tuple(view for view in requests if view.phase == "decode" and not view.padding and view.q_len > 1)
    widths = node.execution.attention.sequence_tokens or tuple(view.q_len for view in verify)
    count = max(resolve_speculative_proposals(runtime), max(widths, default=1) - 1)
    accepted = min(1 + count, float(runtime.mtp_acceptance_length.value_or(0.0)))
    if verify and all(view.draft_acceptance_resolved or view.draft_advanced_tokens for view in verify):
        accepted = sum(commit_tokens_for_view(view) for view in verify) / len(verify)
    cache_mode = runtime.speculative_input.mamba_cache_mode
    kernels = node.execution.kernels
    if kernels.present and (spec := kernels.value.recurrent).present and spec.value.recover_ssm.present:
        aligned = spec.value.recover_ssm.value.align_mode == "mrv2_aligned"
    else:
        aligned = cache_mode == "align"
    return SpeculativeContract(
        operator_choice(method, ("mtp", "eagle3", "dflash", "dspark", "ngram", "dflash2", "draft_model")),
        count, accepted, mrv2_aligned_ssm_copy=aligned,
    )


def declared_kernel_logical(node: LogicalOpNode) -> LeafKernelSpec | None:
    """Resolve any declared ``LeafKernelSpec`` directly from a ``LogicalOpNode``."""
    kernels = node.execution.kernels
    if kernels.present:
        declarations = kernels.value
        recurrent = EMPTY_SLOT if node.semantic_kind in {"state_gather", "state_scatter"} else declarations.recurrent
        for entry in (recurrent, declarations.sparse_indexer, declarations.routing,
                      declarations.hyper_connection, declarations.diffusion):
            if entry.present:
                return entry.value
    transport = node.execution.transport
    if transport.present and transport.value.moe_dispatch.present:
        return transport.value.moe_dispatch.value
    return None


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

    def _owns_logical(self, node: LogicalOpNode) -> bool:
        lowering = node.execution.lowering
        key = lowering.implementation.text_or("") or (lowering.kernel.value.value if lowering.kernel.present else "") or node.semantic_kind
        return uses_leaf_program(node) and node.source_boundary != "call" and key not in self.recipes

    def select(self, op: LogicalOpNode, /) -> RecipeBinding:
        if self._owns_logical(op):
            return self
        return self.programs.select(op)

    def expand(self, ops: tuple[LogicalOpNode, ...], /) -> tuple[LogicalOpNode, ...]:
        if not ops:
            return ()
        if not any(self._owns_logical(node) for node in ops):
            return self.programs.expand(ops)
        return tuple(
            item for node in ops
            for item in ((node,) if self._owns_logical(node) else self.programs.expand((node,)))
        )

    def _checkpoint_for_logical(self, node: LogicalOpNode) -> ResolvedCheckpointQuant:
        if self.model_case.present:
            return self.quant.value
        dtype_code = node_primary_dtype(node)
        dtype_text = dtype_code.value
        standalone_quant = LayerQuantBinding(
            node.layer_idx, dtype_text, dtype_text, dtype_text, dtype_text, dtype_code, "stack_default",
        )
        cache = CacheDtypeBinding(dtype_code, EMPTY_SLOT, EMPTY_SLOT, "", "", False, "ND", "none")
        return ResolvedCheckpointQuant("", EMPTY_SLOT, (standalone_quant,), cache)

    def _compile_isolated_logical(
        self, isolated_node: LogicalOpNode, geometry: Geometry, *, requested_layout: str = "ND",
    ) -> PhysicalKernelOp:
        """Lower one isolated SSA ``LogicalOpNode`` to ``PhysicalKernelOp`` (pure SSA, 0 compile.py bridge)."""
        phase: StepPhase = "prefill" if isolated_node.role == "prefill" else "decode"
        requests: tuple[RequestView, ...] = geometry.requests
        policy = StackBindingPolicy(self.case.runtime.stack_impl, phase, "colocated")
        spec = declared_kernel_logical(isolated_node)
        checkpoint = self._checkpoint_for_logical(isolated_node)
        graph = LogicalModelGraph(
            checkpoint.model_id, checkpoint, self.parallel, phase, "colocated",
            len(isolated_node.requests), 0, 0,
            speculative_contract_logical(isolated_node, requests, runtime=self.case.runtime, feature_plan=self.feature_plan),
            (),
        )
        is_route_norm = isolated_node.execution.moe.ffn_role == _ROUTE_NORMALIZE_ROLE
        # A fused residual carries aliased prefix/materialized returns and
        # an optional history write. Replay the declared ports as a group.
        needs_chain_ports = (
            spec is not None and spec.kind == "hyper_conn" and spec.attn_res.present
            and spec.attn_res.value.fused_chain
        )
        use_model_compile = (
            (spec is None or needs_chain_ports) and self.model_case.present
            and isolated_node.semantic_kind != "sampling" and not is_route_norm
        )
        if spec is None and not use_model_compile:
            validate_standalone_leaf_family(isolated_node)
        if use_model_compile:
            prepared = prepare_rank_inputs(geometry.replica, (isolated_node,))
            if swiglu_boundary_logical(isolated_node) == _SHARED_DEQUANT:
                inputs = shared_swiglu_replay_inputs_logical(isolated_node)
            elif not isolated_node.data_deps and isolated_node.ports.tensor_inputs:
                inputs = tuple(_replay_input(isolated_node, port) for port in isolated_node.ports.tensor_inputs)
            else:
                inputs = ()
            if inputs:
                affine = replace(prepared.affine, inputs={isolated_node.op_id: inputs})
                prepared = replace(prepared, affine=affine)
            physical, = compile_rank(
                geometry.replica, (isolated_node,), self.hw, policy, self.snapshot, self.resolver, graph,
                self.topology, self.feature_plan, self.model_case.value.model, self.model_case.value.runtime, requests,
                prepared=prepared, prepared_replica=geometry.replica,
            )
            if geometry.rank is not None:
                physical = replace(physical, occurrence_key=(geometry.replica, isolated_node.stage, geometry.rank, isolated_node.op_id))
            return leaf_occurrence(physical, self.registry)
        quant = next((entry for entry in checkpoint.layer_bindings if entry.layer_idx == isolated_node.layer_idx), None)
        if quant is None:
            dtype_code = node_primary_dtype(isolated_node)
            dtype_text = dtype_code.value
            quant = LayerQuantBinding(
                isolated_node.layer_idx, dtype_text, dtype_text, dtype_text, dtype_text, dtype_code, "stack_default",
            )
        if isolated_node.semantic_kind == "sampling" or is_route_norm:
            implementation = "declared_sampling" if isolated_node.semantic_kind == "sampling" else "route_normalize"
            abi = ResolvedAbiCapability(
                implementation, implementation, True, EMPTY_SLOT,
                "ascendc", "auto_default", EMPTY_SLOT, abi_verification_basis="caller_unverified",
            )
        else:
            logical_node, = project_logical_nodes((isolated_node,), phase, checkpoint.cache_state_abi)
            abi = self.resolver.resolve_abi(
                logical_op=logical_node, hw=self.hw, cann_abi_snapshot=self.snapshot,
                stack_policy=policy, quant_binding=quant, requested_layout=requested_layout,
                feature_plan=self.feature_plan,
            )
        if spec is None:
            spec = build_kernel_spec(isolated_node, graph, abi, (), requests=requests, feature_plan=self.feature_plan)
        if isinstance(spec, MoeRoutingKernelSpec) and not spec.num_experts and self.model_case.present:
            layers = self.model_case.value.model.layer_plans
            if 0 <= isolated_node.layer_idx < len(layers):
                layer = layers[isolated_node.layer_idx]
                spec = replace(spec, num_experts=layer.num_experts, top_k=layer.top_k or spec.top_k)
        rank = geometry.rank if geometry.rank is not None else self.case.machine.dies[0].rank
        needs_comm = isolated_node.semantic_kind == "mc2_protocol" or isolated_node.execution.moe.megamoe_geometry.present
        comm_group = (
            communication_group(self.topology, geometry.replica, isolated_node, self.hw, owner_rank=rank)
            if needs_comm else EMPTY_SLOT
        )
        return leaf_occurrence(PhysicalKernelOp(
            (geometry.replica, isolated_node.stage, rank, isolated_node.op_id),
            (isolated_node.op_id,), parse_kernel_family(isolated_node.semantic_kind), abi,
            (), (), spec, 0, comm_group, 0, "eager", (), (),
        ), self.registry)

    def physical_logical(
        self, node: LogicalOpNode, geometry: Geometry, *, requested_layout: str = "ND",
    ) -> PhysicalKernelOp:
        """Lower one pure SSA ``LogicalOpNode`` to an isolated Track A ``PhysicalKernelOp``."""
        return self._compile_isolated_logical(
            isolate_for_replay_logical(node), geometry, requested_layout=requested_layout,
        )

    def _build_plan_logical(self, node: LogicalOpNode, geometry: Geometry, *, requested_layout: str = "ND") -> OperatorPlan:
        physical = self.physical_logical(node, geometry, requested_layout=requested_layout)
        leaf = self.registry.lookup(physical).kernel.build_program(physical, self.hw)
        service = leaf.bind_vector_service(dict(self.hw.vector_peaks_tflops))
        lowered = lower_leaf_program(service, self.hw)

        def build(context: RecipeContext) -> _ReplayLeafProgram:
            links = {name: amount for name, amount in context.work.items()
                     if name.startswith("link:") or ":link:" in name}
            return _ReplayLeafProgram(lowered, context.resource_names, context.pool_names, links)

        return OperatorPlan(work_from_op(node), build)

    def prepare(self, op: LogicalOpNode, geometry: Geometry, /) -> tuple[LogicalOpNode, Recipe]:
        if not self._owns_logical(op):
            return self.programs.prepare(op, geometry)
        layout = (op.ports.output_layout.value.format or "ND") if op.ports.output_layout.present else "ND"
        return op, self._build_plan_logical(op, geometry, requested_layout=layout)

    def lower(self, context: RecipeContext) -> Program:
        if isinstance(context.op, LogicalOpNode):
            requests: tuple[RequestView, ...] = context.requests
            _, plan = self.prepare(context.op, Geometry(context.core_count, requests=requests))
            return plan.lower(context)
        raise TypeError("leaf replay requires an operator declaration")
