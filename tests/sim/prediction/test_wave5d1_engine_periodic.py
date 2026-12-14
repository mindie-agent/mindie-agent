# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from collections import UserDict
from collections.abc import Mapping
from dataclasses import FrozenInstanceError, fields
from typing import Literal

import pytest
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    GdnParams,
    KdaParams,
    LeafKernelSpec,
    MatrixKernelSpec,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpRecurrentContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalTensorLayout,
    ResolvedAbiCapability,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.engine import Engine, Event, Resource
from mindie_agent.sim.prediction.engine_periodic import (
    CanonicalState,
    Cursor,
    CycleDetector,
    IntervalDelta,
    PeriodicContractError,
    SettledFrontier,
    StateInterner,
    TemplateRef,
    WindowTile,
    metrics,
    reset_state_caches,
    structural_difference,
    structural_equal,
)
from mindie_agent.sim.prediction.program.binding import RecipeContext, _IdentityValue

pytestmark = pytest.mark.tier0


@pytest.fixture(autouse=True)
def reset_periodic_caches():
    reset_state_caches()
    yield
    reset_state_caches()


def test_engine_frontier_reuses_static_template() -> None:
    engine = Engine((Resource("cube", 1.0),), backend=Slot.of("python"))
    try:
        engine.submit("compute", {"cube": 4.0}, caps={"cube": 1.0}, placement={"cube": (0,)})
        epoch = engine._memory_epoch()
        normalized = engine._periodic_state(epoch)
        first = SettledFrontier(0, epoch, normalized, (), 1)
        second = SettledFrontier(0, epoch, engine._periodic_state(epoch), (), 1)
        assert first.state_form == second.state_form == "engine"
        left, right = first.canonical_state, second.canonical_state
        assert left is not None and right is not None
        assert left.template is right.template
        assert left.dynamic == right.dynamic
        assert left.retained_bytes > 0
        assert left.version < right.version
        assert first == second
        assert hash(first) == hash(second)
        assert [item.name for item in fields(first)] == [
            "now", "epoch", "normalized_state", "cursors", "sequence",
        ]
        assert metrics()["canonical_frames"] == 2
        assert metrics()["template_hits"] == 1
    finally:
        engine.close()


def test_detector_requires_two_periods_and_returns_bounded_correspondence() -> None:
    detector = CycleDetector()
    amounts = {"cube": 2.0}
    interval = IntervalDelta(
        2.0, {3: (1, 1)}, 2, amounts, {"cube": 1.0}, 1,
        {("scratch", 0): 8.0}, 1, False, allocation_grants=1,
        deliveries_by_counter={"output": 4.0}, hbm_accounting={"write": 8.0},
        clock_steps=(1.0, 1.0),
    )
    amounts["cube"] = 999.0
    state = (["same"],)
    initial = SettledFrontier(0.0, "epoch", state, (Cursor(3, 0, 10, 1, 0, (0,)),), 0)
    assert initial.state_form == "raw"
    assert detector.observe(initial, None, stop_at=10.0) is None
    state[0].append("changed after capture")
    middle = SettledFrontier(2.0, "epoch", (["same"],), (Cursor(3, 0, 10, 2, 1, (0,)),), 2)
    assert detector.observe(middle, interval, stop_at=10.0) is None
    last = SettledFrontier(4.0, "epoch", (["same"],), (Cursor(3, 0, 10, 3, 2, (0,)),), 4)
    skip = detector.observe(last, interval, stop_at=10.0)
    assert skip is not None
    assert skip.cycles == 2
    assert skip.correspondence.run(3).next_issue_after == 5
    assert skip.correspondence.window == (WindowTile(3, 2, 4),)
    assert skip.correspondence.event_sequence_offset == 4
    assert skip.correspondence.tile_offset_by_run == {3: 2}
    total = skip.total_delta()
    assert total.dt == 4.0
    assert total.issued_retired_by_run == {3: (2, 2)}
    assert total.service_by_resource == {"cube": 4.0}
    assert total.busy_by_resource == {"cube": 2.0}
    assert total.deliveries_by_counter == {"output": 8.0}
    assert total.hbm_accounting == {"write": 16.0}
    assert total.per_unit_peaks == {("scratch", 0): 8.0}
    assert detector.stats()["skipped_cycles"] == 2


def test_interner_checks_collisions_and_evicts_generations() -> None:
    interner = StateInterner(limit=2)
    raw = ([True],)
    first = interner.intern(raw, generation="one", fingerprint=7)
    raw[0].append(False)
    assert interner.intern(([True],), generation="one", fingerprint=7) is first
    second = interner.intern(([1],), generation="one", fingerprint=7)
    assert first.template != second.template
    assert interner.stats()["templates"] == 2

    canonical = CanonicalState(first, ({"residue": [1]},))
    owned = SettledFrontier(0.0, "one", canonical, (), 0)
    assert owned.state_form == "canonical"
    assert owned.canonical_state is canonical
    with pytest.raises(FrozenInstanceError):
        owned.now = 1.0
    interner.intern(([True],), generation="two", fingerprint=7)
    assert interner.stats()["evictions"] == 2
    assert interner.stats()["templates"] == 1
    with pytest.raises(PeriodicContractError, match="periodic_canonical_generation_mismatch"):
        SettledFrontier(0.0, "two", canonical, (), 0)


def test_snapshot_keeps_container_types_and_rejects_invalid_evidence() -> None:
    assert structural_equal(UserDict({"a": [1], "b": {2}}), UserDict({"b": {2}, "a": [1]}))
    assert not structural_equal(UserDict({"a": [1]}), {"a": [1]})
    assert not structural_equal(-0.0, 0.0)
    assert structural_difference({"a": [1]}, {"a": [True]}) == "state['a'][0]:type:int!=bool"
    with pytest.raises(PeriodicContractError, match="periodic_state_nan"):
        structural_equal((float("nan"),), ())
    with pytest.raises(PeriodicContractError, match="periodic_template_snapshot_invalid"):
        TemplateRef.from_validated(1, "epoch", 0, ("int", True), "", 1)
    with pytest.raises(PeriodicContractError, match="periodic_duplicate_run_id"):
        cursor = Cursor(3, 0, 4, 1, 0, (0,))
        SettledFrontier(0.0, "epoch", (), (cursor, cursor), 0)


def _ssa_logical_op(
    op_id: str,
    *,
    semantic_kind: KernelFamily = "matmul",
    layer_idx: int = 1,
    role: LogicalRole = "decode",
    data_deps: tuple[str, ...] = (),
    control_deps: tuple[str, ...] = (),
    input_producers: tuple[tuple[int, str, str], ...] = (),
    lowering: OpLoweringContract | None = None,
    execution: OpExecutionContract | None = None,
    capture_seg: tuple[str, str, int] | None = None,
    source_boundary: Literal["", "kernel", "call"] = "",
) -> LogicalOpNode:
    resolved_exec = execution if execution is not None else OpExecutionContract(
        lowering=lowering if lowering is not None else OpLoweringContract(),
    )
    capture = (
        Slot.of(PhysicalCaptureDeclaration(
            layer=Slot.of(layer_idx),
            segment=Slot.of(CaptureSegmentKey(*capture_seg)),
            graph_captured=Slot.of(True),
        ))
        if capture_seg is not None
        else EMPTY_SLOT
    )
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind=semantic_kind,
        layer_idx=layer_idx,
        role=role,
        logical_inputs=(TensorSpec("x", (8, 64), DTypeCode.BF16, 1024),),
        logical_outputs=(TensorSpec("y", (8, 64), DTypeCode.BF16, 1024),),
        data_deps=data_deps,
        control_deps=control_deps,
        quant_role="compute",
        input_producers=input_producers,
        execution=resolved_exec,
        capture=capture,
        stage=0,
        requests=("req:0",),
        stream="main",
        source_boundary=source_boundary,
    )


def _ssa_physical_op(
    op_id: str,
    *,
    layer_idx: int = 1,
    family: KernelFamily = "matmul",
    implementation_id: str = "aclnn_gemm",
    data_deps: tuple[str, ...] = (),
    control_deps: tuple[str, ...] = (),
    spec: LeafKernelSpec | None = None,
    input_ports: tuple[TensorPortContract, ...] = (),
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(
        implementation_id=implementation_id,
        aclnn_symbol="aclnnMatmul",
        abi_available=True,
        fallback_reason=EMPTY_SLOT,
        launch_path="aclnn",
        binding_origin="caller",
        comm_quant_mode=EMPTY_SLOT,
        abi_id="abi.matmul.v1",
    )
    tensor = PhysicalTensorLayout("y", (8, 64), (8, 64), "ND", DTypeCode.BF16, 1024, 1024)
    return PhysicalKernelOp(
        occurrence_key=(0, 0, layer_idx, op_id),
        source_logical_ids=(op_id,),
        family=family,
        abi_binding=abi,
        inputs=(tensor,),
        outputs=(tensor,),
        spec=spec if spec is not None else MatrixKernelSpec(m=8, n=64, k=64),
        workspace_bytes=0,
        hccl_group=EMPTY_SLOT,
        stream_id=0,
        capture_mode="eager",
        data_deps=data_deps,
        control_deps=control_deps,
        input_ports=input_ports,
    )


def _program_recipe_context(
    op: LogicalOpNode | PhysicalKernelOp,
    *,
    native_work: Mapping[str, float] | None = None,
    service_identity: Mapping[str, _IdentityValue] | None = None,
) -> RecipeContext:
    return RecipeContext(
        op=op,
        work={"cube@0": 1024.0, "vector@0": 256.0, "hbm@0": 2048.0},
        resource_names={
            "cube": "cube@0", "vector": "vector@0", "hbm": "hbm@0",
            "mte2_aic": "mte2_aic@0", "mte2_aiv": "mte2_aiv@0",
        },
        rates={"cube@0": 1e12, "vector@0": 1e11, "hbm@0": 1e12, "mte2_aic@0": 1e12, "mte2_aiv@0": 1e12},
        core_count=24,
        native_work=native_work if native_work is not None else {"cube": 1024.0, "vector": 256.0},
        service_identity=service_identity,
    )


def test_b4_program_binding_and_audit_pure_ssa() -> None:
    from dataclasses import replace

    from mindie_agent.sim import api
    from mindie_agent.sim.prediction.mechanism import Work
    from mindie_agent.sim.prediction.program.implementation_audit import (
        add_input_ports,
        capture_partition,
        capture_segment_key,
        input_ports,
        nested_boundary,
    )
    from mindie_agent.sim.schema.common import ModelingError

    logical = _ssa_logical_op(
        "s0.l1.mm",
        data_deps=("s0.l1.norm",),
        input_producers=((0, "s0.l1.norm", "out"),),
        lowering=OpLoweringContract(
            kernel=Slot.of(SymbolName("dense_gemm")),
            implementation=Slot.of("split_impl"),
            execution_core=Slot.of("aic"),
        ),
        capture_seg=("pool0", "inv0", 0),
    )
    phys = _ssa_physical_op(
        "s0.l1.phys_mm",
        data_deps=("s0.l1.norm",),
        input_ports=(TensorPortContract(
            "x", "ND", DTypeCode.BF16, (8, 64), (8, 64), 1024, 1024,
            producer_op_id="s0.l1.norm", producer_port_name="out",
        ),),
    )

    ctx_l = _program_recipe_context(logical, native_work={"cube": 4096.0})
    ctx_p = _program_recipe_context(phys, native_work={"vector": 512.0})
    assert ctx_l.logical_op is logical and ctx_l.physical_op is None
    assert ctx_p.physical_op is phys and ctx_p.logical_op is None
    assert ctx_l.read_pipe() == "mte2_aic"
    assert ctx_p.read_pipe() == "mte2_aiv"
    assert _program_recipe_context(phys, native_work={}).read_pipe() == "mte2_aic"

    ph_l = ctx_l.for_phase(Work(resources={"vector": 64.0}), kernel="phase_k", dtype="fp16", layout="strided")
    assert isinstance(ph_l.op, LogicalOpNode)
    assert ph_l.op.logical_outputs[0].dtype is DTypeCode.FP16
    assert ph_l.op.logical_attrs.view == Slot.of(True)
    assert ph_l.op.execution.lowering.kernel == Slot.of(SymbolName("phase_k"))

    ph_p = ctx_p.for_phase(Work(resources={"vector": 64.0}), kernel="phase_p", dtype="fp16")
    assert isinstance(ph_p.op, PhysicalKernelOp)
    assert ph_p.op.abi_binding.implementation_id == "phase_p"
    assert ph_p.op.outputs[0].dtype is DTypeCode.FP16

    with pytest.raises(ModelingError, match="physical_resource_rate_missing:unknown_res:matmul:dense_gemm"):
        ctx_l.bind(Work(resources={"unknown_res": 1.0}))

    seg_l = capture_segment_key(logical)
    assert seg_l is not None and seg_l.capture_pool_key == "pool0"
    assert capture_segment_key(phys) is None
    case = api.compose_case("qwen3-32b", "Ascend910_9362", options={
        "layers": 2, "quant": "bf16", "va_recommended": False,
        "prompt_tokens": 32, "output_tokens": 8, "concurrency": 1,
    })
    rt = replace(case.runtime, graph_mode="aclgraph", splitting_ops=Slot.of(("split_impl",)))
    part = capture_partition((logical, phys), rt, replay_scope="piecewise")
    assert part is not None
    assert part["s0.l1.mm"][0] is False and part["s0.l1.phys_mm"][0] is True

    assert input_ports(logical) == ({"op": "s0.l1.norm", "output": "out"},)
    assert input_ports(phys) == ({"op": "s0.l1.norm", "output": "out"},)
    extended = add_input_ports(logical, ({"op": "s0.l1.bias", "output": "out"},))
    assert extended.ports.input_bindings.present
    assert PortBindingRecord(NodeId("s0.l1.bias"), PortName("out")) in extended.ports.input_bindings.value
    assert nested_boundary(logical) == {}


def test_b4_program_invocation_kernel_groups_and_physical_key_pure_ssa() -> None:
    from dataclasses import replace

    from mindie_agent.sim import api
    from mindie_agent.sim.ir.op_domain_contracts import KernelGroupBuffer, KernelGroupDeclaration
    from mindie_agent.sim.prediction.program.invocation import (
        InvocationPolicy,
        InvocationRecord,
        hardware_invocation,
        invocation_identity,
    )
    from mindie_agent.sim.prediction.program.kernel_groups import KernelGroups, declaration
    from mindie_agent.sim.prediction.program.physical_key import (
        operator_contract_key,
        physical_id,
        physical_key,
        physical_signature,
    )
    from mindie_agent.sim.prediction.program.stages import KernelProgram, Stage
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.hardware import Device
    from mindie_agent.sim.schema.invocation import InvocationTiming

    class _NoopRecipe:
        def lower(self, context: RecipeContext) -> KernelProgram:
            return KernelProgram((Stage("run", {"cube@0": 1.0}),), context.minimum_ms)

    device = Device(
        0, 64 * 1024**3, (("cube", 1e12),), (("cube", 1e12),),
        compute_units=24, sku="Ascend910_9362",
        kernel_invocations=(("cube", InvocationTiming(0.02, 0.05)), ("vector", InvocationTiming(0.01, 0.03))),
    )
    dense_low = OpLoweringContract(kernel=Slot.of(SymbolName("dense_gemm")), launch_count=Slot.of(2))
    logical_l1 = _ssa_logical_op("s0.l1.mm", layer_idx=1, data_deps=("s0.l1.norm",), lowering=dense_low)
    logical_l5 = _ssa_logical_op("s0.l5.mm", layer_idx=5, data_deps=("s0.l5.norm",), lowering=dense_low)
    phys_l1 = _ssa_physical_op("s0.l1.mm", layer_idx=1, data_deps=("s0.l1.norm",))
    phys_l5 = _ssa_physical_op("s0.l5.mm", layer_idx=5, data_deps=("s0.l5.norm",))
    phys_alt = _ssa_physical_op("s0.l5.mm", layer_idx=5, implementation_id="aclnn_gemm_v2", data_deps=("s0.l5.norm",))

    # physical_key alpha-renaming across layers & collision resistance
    assert physical_key(logical_l1) == physical_key(logical_l5)
    assert physical_signature(logical_l1) == physical_signature(logical_l5)
    assert physical_id(logical_l1) == physical_id(logical_l5)
    assert operator_contract_key(logical_l1) == operator_contract_key(logical_l5)
    assert physical_key(phys_l1) == physical_key(phys_l5)
    assert physical_id(phys_l1) == physical_id(phys_l5)
    assert physical_key(phys_l5) != physical_key(phys_alt)

    # invocation identity, policy matching, and hardware_invocation
    recipe = _NoopRecipe()
    case = api.compose_case("qwen3-32b", "Ascend910_9362", options={
        "layers": 2, "quant": "bf16", "va_recommended": False,
        "prompt_tokens": 32, "output_tokens": 8, "concurrency": 1,
    })
    id_l = invocation_identity(case, logical_l1, "decode", device)
    id_p = invocation_identity(case, phys_l1, "decode", device)
    assert id_l["kernel"] == "dense_gemm" and id_l["dtype"] == "bf16" and id_l["replay_scope"] == "decode"
    assert id_p["kernel"] == "aclnn_gemm" and id_p["dtype"] == "bf16" and id_p["layout"] == "ND"
    ctx_l = _program_recipe_context(logical_l1, service_identity=id_l)
    ctx_p = _program_recipe_context(phys_l1, service_identity=id_p)
    policy = InvocationPolicy((
        {"match": {"family": "matmul"}, "startup_ms": 0.05, "minimum_ms": 0.1},
        {"match": {"family": "matmul", "kernel": "fused_k"}, "startup_ms": 0.08, "minimum_ms": 0.12},
    ))
    sel_l = policy.select(ctx_l, recipe, devices=(device,))
    sel_p = policy.select(ctx_p, recipe, devices=(device,))
    assert sel_l is not None and sel_l[0].startup_ms == pytest.approx(0.05)
    assert sel_p is not None and sel_p[0].minimum_ms == pytest.approx(0.1)
    hw_sel = hardware_invocation(ctx_l, (device,))
    assert hw_sel is not None and hw_sel[0].startup_ms == pytest.approx(0.02) and hw_sel[0].minimum_ms == pytest.approx(0.05)

    # kernel_groups: Checkpoint #1 control_deps external enforcement + entry_dependencies + LogicalOpNode finish
    buf = KernelGroupBuffer("b0", "l1", 1024.0, (0,))
    g_entry = _ssa_logical_op(
        "s0.l1.g0",
        lowering=OpLoweringContract(kernel_group=Slot.of(KernelGroupDeclaration("grp0", SymbolName("fused_k"), True, False, (buf,)))),
    )
    g_exit = _ssa_logical_op(
        "s0.l1.g1",
        data_deps=("s0.l1.g0",),
        control_deps=("s0.l1.ctrl_pre",),
        lowering=OpLoweringContract(kernel_group=Slot.of(KernelGroupDeclaration("grp0", SymbolName("fused_k"), False, True))),
    )
    bad_consumer = _ssa_logical_op("s0.l1.bad", control_deps=("s0.l1.g0",))
    assert declaration(g_entry) is not None and declaration(phys_l1) is None

    engine = Engine((Resource("cube@0", 1.0),), pools={"l1@0": 4096.0}, backend=Slot.of("python"))
    try:
        recorded: list[InvocationRecord] = []

        class _Exec:
            def __init__(self) -> None:
                self.engine = engine
                self.streams: dict[tuple[int, int, str], Event] = {}
                self.stage_dies: dict[tuple[int, int], tuple[Device, ...]] = {(0, 0): (device,)}
                self.invocations = policy
                self.cost = self

            def record_invocation(self, rec: InvocationRecord) -> None:
                recorded.append(rec)

        exec_env = _Exec()
        with pytest.raises(ModelingError, match="device_kernel_group_external_dependency_requires_exit:s0.l1.g0"):
            KernelGroups(exec_env, (g_entry, g_exit, bad_consumer), 0, "r0")

        groups = KernelGroups(exec_env, (g_entry, g_exit), 0, "r0")
        ctrl_ev = engine.submit("ctrl_pre")
        assert groups.entry_dependencies(g_entry, {"s0.l1.ctrl_pre": ctrl_ev}) == (ctrl_ev,)
        ready = groups.phase_ready(g_entry, ctrl_ev, "g0")
        ctx_entry = replace(
            _program_recipe_context(g_entry, service_identity=invocation_identity(case, g_entry, "decode", device)),
            pool_names={"l1": "l1@0"},
        )
        ctx_exit = _program_recipe_context(g_exit, service_identity=invocation_identity(case, g_exit, "decode", device))
        groups.finish(g_entry, ctx_entry, recipe, ready, (0, 0, "main"))
        done = groups.finish(g_exit, ctx_exit, recipe, ready, (0, 0, "main"))
        assert done is groups.groups["grp0"].completion
        assert len(recorded) == 1 and recorded[0]["match"] == {"family": "matmul", "kernel": "fused_k"}
        assert recorded[0]["startup_ms"] == pytest.approx(0.08)

        # PhysicalKernelOp entry cleanly rejected in finish()
        groups_bad = KernelGroups(exec_env, (g_entry, g_exit), 0, "r0b")
        groups_bad.phase_ready(g_entry, ctrl_ev, "g0b")
        groups_bad.finish(g_entry, _program_recipe_context(phys_l1), recipe, ready, (0, 0, "main"))
        with pytest.raises(ModelingError, match="device_kernel_group_entry_requires_operator"):
            groups_bad.finish(g_exit, ctx_exit, recipe, ready, (0, 0, "main"))
    finally:
        engine.close()


def test_b4_program_recipes_expand_recurrent_and_ast_purity() -> None:
    import ast
    from pathlib import Path

    from mindie_agent.sim.prediction.mechanism import Geometry
    from mindie_agent.sim.prediction.program.binding import Recipe
    from mindie_agent.sim.prediction.program.recipes import (
        CONTROL,
        ExecutionPrograms,
        RecurrentScan,
        expand_call_logical,
        uses_leaf_program,
    )
    from mindie_agent.sim.prediction.program.stages import KernelProgram, Stage
    from mindie_agent.sim.schema.common import ModelingError

    # uses_leaf_program MegaMoE via typed native_kind (0 .recipe)
    mega_node = _ssa_logical_op(
        "s0.l1.mega", semantic_kind="custom",
        lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("MegaMoe"))),
    )
    assert uses_leaf_program(mega_node)

    # expand_call_logical remaps data_deps, control_deps, input_producers, ports.input_bindings
    call_node = _ssa_logical_op(
        "s0.l1.call", semantic_kind="custom",
        data_deps=("ext_d",), control_deps=("ext_c",),
        lowering=OpLoweringContract(implementation=Slot.of("my_call")),
        capture_seg=("pool0", "inv0", 1), source_boundary="call",
    )

    def _expand_children(parent: LogicalOpNode) -> tuple[LogicalOpNode, ...]:
        c1 = _ssa_logical_op("c1", semantic_kind="vector")
        c2 = _ssa_logical_op(
            "c2", semantic_kind="matmul", data_deps=("c1",), control_deps=("c1",),
            input_producers=((0, "c1", "y"),),
        )
        c2 = LogicalOpNode(
            op_id=c2.op_id, semantic_kind=c2.semantic_kind, layer_idx=c2.layer_idx, role=c2.role,
            logical_inputs=c2.logical_inputs, logical_outputs=c2.logical_outputs,
            data_deps=c2.data_deps, control_deps=c2.control_deps, quant_role=c2.quant_role,
            input_producers=c2.input_producers,
            ports=OpPortContract(input_bindings=Slot.of((PortBindingRecord(NodeId("c1"), PortName("y")),))),
        )
        return (c1, c2)

    expanded = expand_call_logical(call_node, _expand_children)
    assert [n.op_id for n in expanded] == ["s0.l1.call/c1", "s0.l1.call/c2", "s0.l1.call"]
    assert expanded[1].data_deps == ("ext_d", "s0.l1.call/c1")
    assert expanded[1].control_deps == ("ext_c", "s0.l1.call/c1")
    assert expanded[1].input_producers == ((0, "s0.l1.call/c1", "y"),)
    assert expanded[1].ports.input_bindings.value == (PortBindingRecord(NodeId("s0.l1.call/c1"), PortName("y")),)
    assert expanded[2].semantic_kind == "barrier" and expanded[2].data_deps == ("s0.l1.call/c2",)

    # ExecutionPrograms select/expand/prepare on LogicalOpNode & PhysicalKernelOp
    class _LogicalRecipe:
        kernels_logical = staticmethod(_expand_children)

        def prepare_logical(self, op: LogicalOpNode, geometry: Geometry) -> tuple[LogicalOpNode, Recipe]:
            return op, self

        def lower(self, context: RecipeContext) -> KernelProgram:
            return KernelProgram((Stage("noop", keep_empty=True),), context.minimum_ms)

    book = ExecutionPrograms({"my_call": _LogicalRecipe(), "s0.l1.prefetch": CONTROL, "aclnn_gemm": CONTROL})
    assert len(book.expand((call_node,))) == 3
    prefetch_node = _ssa_logical_op("s0.l1.prefetch", semantic_kind="prefetch")
    assert book.select(prefetch_node) is CONTROL
    assert book.select(_ssa_physical_op("s0.l1.p", implementation_id="aclnn_gemm")) is CONTROL

    # RecurrentScan on LogicalOpNode and PhysicalKernelOp (GDN + KDA)
    rec_logical = _ssa_logical_op(
        "s0.l1.scan", semantic_kind="recurrent_scan",
        execution=OpExecutionContract(
            recurrent=OpRecurrentContract(chunks=Slot.of(2), chunk=Slot.of(64)),
            attention=OpAttentionContract(heads=Slot.of(8), sequence_tokens=(96,)),
            token_work=OpTokenWorkContract(tokens=Slot.of(96)),
        ),
    )
    prog_l = RecurrentScan().lower(_program_recipe_context(rec_logical))
    assert prog_l.template.indexed_panels == 2
    gdn_phys = _ssa_physical_op(
        "s0.l1.gdn", family="recurrent_scan",
        spec=RecurrentKernelSpec(lengths=(96,), gdn=Slot.of(GdnParams(hq=8, hk=8, hv=8, dk=64, dv=64, chunk_size=64))),
    )
    kda_phys = _ssa_physical_op(
        "s0.l1.kda", family="recurrent_scan",
        spec=RecurrentKernelSpec(lengths=(64, 32), kda=Slot.of(KdaParams(heads=8, key_heads=8, dk=64, dv=64, chunk_size=64))),
    )
    assert RecurrentScan().lower(_program_recipe_context(gdn_phys)).template.indexed_panels == 2
    assert RecurrentScan().lower(_program_recipe_context(kda_phys)).template.indexed_panels == 2

    with pytest.raises(ModelingError, match="unmodeled_operator_mechanism:prefetch:prefetch"):
        CONTROL.lower(_program_recipe_context(prefetch_node))

    # AST Purity & LOC Ratchet Lock across all 6 prediction/program/*.py files
    prog_dir = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "program"
    baselines = {
        "binding.py": 1096, "implementation_audit.py": 241, "invocation.py": 475,
        "kernel_groups.py": 281, "physical_key.py": 571, "recipes.py": 583,
    }
    dead_symbols = {
        "MacServiceTilingRecipe", "ResourceEnvelope", "GENERIC_MATRIX_PROGRAM",
        "LEGACY_CAPTURE_ORDINAL", "capture_fusion_overlap", "field_disposition",
        "replaced_occurrences", "member_contracts",
    }
    total_loc = 0
    for filename, baseline_loc in baselines.items():
        source = (prog_dir / filename).read_text(encoding="utf-8")
        loc = len(source.splitlines())
        total_loc += loc
        assert loc <= baseline_loc, f"{filename} LOC {loc} > baseline {baseline_loc}"
        assert "# type: ignore" not in source, f"banned type:ignore in {filename}"
        assert "contextlib" not in source, f"banned contextlib.suppress in {filename}"
        tree = ast.parse(source, filename=filename)
        recipe_reads = [
            node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "recipe"
        ]
        if filename == "recipes.py":
            assert len(recipe_reads) <= 1, f"recipes.py .recipe reads {recipe_reads}"
        else:
            assert recipe_reads == [], f"{filename} unexpected .recipe reads at {recipe_reads}"
        defined = {
            node.name for node in ast.walk(tree)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        } | {
            t.id for node in ast.walk(tree) if isinstance(node, ast.Assign)
            for t in node.targets if isinstance(t, ast.Name)
        }
        assert not (defined & dead_symbols), f"{filename} revived dead symbols: {defined & dead_symbols}"
    assert total_loc < sum(baselines.values()), f"net LOC {total_loc} not below baseline {sum(baselines.values())}"
