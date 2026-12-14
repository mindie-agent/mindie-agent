# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Drive a fourth compute architecture and a CXL-backed state transfer through Sim."""

import io
import json
import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.mcp.server import create_server
from mindie_agent.sim.backends.abi_registry import (
    register_abi_snapshot,
    registered_soc_archs,
    replace_abi_snapshot,
    unregister_abi_snapshot,
)
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.hub.evaluator import (
    evaluate_physical_plan,
    leaf_occurrence,
    lower_physical_kernel,
    submit_iteration_plan,
)
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import FabricPortKey, canonical_json_value
from mindie_agent.sim.ir.leaf_linkage import StreamEventHandle
from mindie_agent.sim.ir.leaf_program import (
    LeafStageSpec,
    ResourceWorkTerms,
    SyncEdge,
    fabric_pipe_work,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.capacity import HBM, Memory, StoragePoolId
from mindie_agent.sim.prediction.engine import Engine
from mindie_agent.sim.prediction.scheduling import (
    FragmentConductor,
    ProgramFragment,
    RestartBindings,
    RestartCheckpoint,
    RestartEvent,
    RestartRun,
    RestartSeed,
)
from mindie_agent.sim.public.api_support import compile_origin_step, project_origin_step
from mindie_agent.sim.public.contracts import Extension, Provider, load_extensions
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.reconciliation.projection import project_expected_step_plan
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot
from mindie_agent.sim.schema.json_wire import encode_json, plain_json_object
from mindie_agent.sim.schema.operators import StateEffect
from mindie_agent.sim.schema.step import StepRequest, json_payload
from mindie_agent.sim.sweep import sweep_topologies_iter
from tests.sim.spec_oracle.test_closure_oracles import decode_plan_fixture

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_ARCH = "A6-W5D2"
_SKU = "W5D2-Compute"
_CXL = StoragePoolId("CXL_POOL")
_PORT = FabricPortKey("pcie_rc", 0, _CXL.value, "h2d")
_BYTES = 4096
_DMA_MS = 0.01
_LINK_RATE = _BYTES / _DMA_MS
_STEP = StepRequest("decode", tokens=1, context=32, sequences=1, scope="model", admission_mode=_PROBE)
_MOTIF = "cxl_checkpoint_restore"
_DMA_EVENT = "cxl_checkpoint_restored"
_PLAN_ENV = "WAVE5D2_CXL_PLAN"


@pytest.fixture
def extended_case():
    initial = registered_soc_archs()
    assert set(initial) == {"A2", "A3", "A5"}
    assert _ARCH not in initial
    case = compose_case("qwen3-8b", "a2", options={"tp": 1, "layers": 1, "quant": "bf16", "admission_mode": _PROBE})
    pools = Memory(case).policy.storage_pools
    assert _CXL not in pools
    assert _PORT.engine_resource_name not in Engine([]).resources
    base = resolve_abi_registry().get_snapshot("A2")
    embedding_entries = tuple(
        row for row in resolve_abi_registry().get_snapshot("A3").entries
        if row.abi_id == "aclnnEmbedding"
    )
    catalog = AbiCatalogSnapshot.create(
        _ARCH, _SKU, base.stack_or_cann_version,
        tuple(replace(row, device_arch=_ARCH) for row in (*base.entries, *embedding_entries)),
        schema_version=base.schema_version,
    )
    _, env, _, _ = compile_origin_step(case, _STEP)
    vector_rates = {f"vector_{dtype}": rate * 1e12 for dtype, rate in env.hardware.vector_peaks_tflops
                    if dtype != "vector"}
    dies = tuple(replace(die, arch_family=_ARCH, sku=_SKU,
                         rates=tuple(sorted((dict(die.rates) | vector_rates).items())))
                 for die in case.machine.dies)
    machine = replace(case.machine, arch_family=_ARCH, sku=_SKU, dies=dies, topology_options=(
        *case.machine.topology_options, ("storage_pools", {_CXL.value: {"capacity_bytes": _BYTES}}),
    ))
    memory = {**case.runtime.memory, "storage_pools": [pool.value for pool in (*pools, _CXL)]}
    register_abi_snapshot(catalog)
    try:
        assert set(registered_soc_archs()) == {*initial, _ARCH}
        yield replace(case, machine=machine, runtime=replace(case.runtime, memory=memory)), catalog
    finally:
        if _ARCH in registered_soc_archs():
            unregister_abi_snapshot(_ARCH)
        assert registered_soc_archs() == initial


class CxlRestoreLeaf:
    """Lower embedding with a prerequisite CXL checkpoint transfer."""

    def __init__(self, ordinary):
        self.ordinary = ordinary

    def build_program(self, op, hw):
        ordinary = self.ordinary.build_program(op, hw)
        assert ordinary.execution_kind == "dag" and ordinary.stages
        transfer = fabric_pipe_work("hccl_rx", _BYTES, _PORT, _LINK_RATE)
        work = ResourceWorkTerms(extended=(transfer,))
        stream = ordinary.stream_overlap
        signal = StreamEventHandle(_DMA_EVENT, op.occurrence_key[-1], stream.stream_id, stream.stream_domain, _MOTIF)
        return replace(
            ordinary,
            stream_overlap=replace(stream, signal_events=(*stream.signal_events, signal)),
            total_work=replace(ordinary.total_work, extended=(*ordinary.total_work.extended, transfer)),
            stages=(LeafStageSpec(_MOTIF, work=work), *ordinary.stages),
            sync_edges=(*ordinary.sync_edges, *(SyncEdge(_MOTIF, stage.stage_id) for stage in ordinary.stages)),
        )


def _compile_cxl_step(case, request, **options):
    compiler, env, _, ordinary = compile_origin_step(case, request, **options)
    op = next(op for _, ops in ordinary.kernels_by_rank for op in ops if op.family == "embedding")
    defaults = DefaultLeafFamilyRegistry()
    bound = leaf_occurrence(op, defaults)
    embedding = defaults.lookup(bound)
    extension = replace(embedding, kernel=CxlRestoreLeaf(embedding.kernel))
    registry = DefaultLeafFamilyRegistry(tuple(
        extension if item is embedding else item for item in defaults.descriptors()
    ))
    spine = CanonicalOriginSpine(case, leaf_registry=Slot.of(registry))
    program = spine.lower_kernel(op, env.hardware).source
    assert program.stages[0].work.extended == (fabric_pipe_work("hccl_rx", _BYTES, _PORT, _LINK_RATE),)
    assert defaults.lookup(bound) is embedding
    plan = replace(ordinary, sealed_leaf_programs=((op.occurrence_key, program),))
    return compiler, env, ordinary, plan, op


def _registered_plan():
    return decode_plan_fixture(Path(os.environ[_PLAN_ENV]).read_bytes())


def _restore_step(*, case, request, primitives, primitive_table, **_options):
    assert (request.phase, request.tokens, request.context, request.sequences, request.scope) == (
        _STEP.phase, _STEP.tokens, _STEP.context, _STEP.sequences, _STEP.scope,
    )
    options = {"primitives": primitives, "primitive_table": primitive_table}
    if request.requests:
        # SLA supplies explicit request views that need their own sealed workload scope.
        compiler, env, _, plan, _ = _compile_cxl_step(case, request, **options)
    else:
        compiler, env, _, _ = compile_origin_step(case, request, **options)
        plan = _registered_plan()
    receipt = evaluate_physical_plan(plan)
    return project_origin_step(
        case, request, env, plan, receipt, rewritten=plan,
        primitive_table=compiler.primitive_table.value_or(None), scenario_digest=plan.resolved_deployment_sha256,
    )


def cxl_extension():
    return Extension(_MOTIF, "1.0.0", (Provider("step", _MOTIF, _restore_step),))


def test_fourth_arch_cxl_provider_closure(extended_case, tmp_path, capsys, monkeypatch):
    case, catalog = extended_case
    _, env, ordinary, plan, op = _compile_cxl_step(case, _STEP)
    assert env.hardware.soc_arch == _ARCH
    assert env.hardware.canonical_sku == _SKU
    assert env.abi_snapshot.manifest_sha256 == catalog.payload_sha256
    reference = evaluate_physical_plan(ordinary)
    receipt = evaluate_physical_plan(plan)
    original = next(row for row in reference.kernels if row.occurrence_key == op.occurrence_key)
    restored = next(row for row in receipt.kernels if row.occurrence_key == op.occurrence_key)
    assert restored.duration_ns >= round(_DMA_MS * 1e6) > original.duration_ns
    reconciliation = project_expected_step_plan(receipt, plan, rank=0, scope=_STEP.scope)
    assert reconciliation.receipt_sha256 == receipt.receipt_sha256
    expected = next(row for row in reconciliation.kernels if row.occurrence_key == op.occurrence_key)
    assert expected.duration_ns == restored.duration_ns
    assert restored.aclnn_symbol == original.aclnn_symbol == "aclnnEmbedding"

    plan_path = tmp_path / "sealed-plan.json"
    wire = encode_json(canonical_json_value(plan)).encode()
    plan_path.write_bytes(wire)
    monkeypatch.setenv(_PLAN_ENV, str(plan_path))
    assert encode_json(canonical_json_value(_registered_plan())).encode() == wire
    assert _registered_plan().physical_plan_sha256 == plan.physical_plan_sha256

    case_path = tmp_path / "fourth-arch.json"
    case_path.write_text(json.dumps(plain_json_object(case.to_dict())), encoding="utf-8")
    options = ["--admission-mode", _PROBE.value, "--phase", "decode", "--tokens", "1", "--context", "32", "--sequences", "1", "--scope", "model"]
    entry_point = "tests.sim.extensions.test_wave5d2_fourth_arch_cxl_pool:cxl_extension"
    assert cli_main(["sim", "predict", "step", str(case_path), *options,
                     "--extension-entry-point", entry_point, "--provider", _MOTIF]) == 0
    cli = json.loads(capsys.readouterr().out)
    context = load_extensions(extensions=cxl_extension())
    sdk_result = evaluate_step(case, _STEP, extensions=context, provider=_MOTIF)
    sdk = json_payload(sdk_result)
    nominal = json_payload(evaluate_step(case, _STEP))
    assert cli["span_ms"] == sdk["span_ms"] > nominal["span_ms"] > 0
    assert cli["graph_id"] == sdk["graph_id"]
    assert sdk_result.physical_plan.physical_plan_sha256 == plan.physical_plan_sha256
    assert sdk_result.evaluated_origin.receipt_sha256 == receipt.receipt_sha256

    # MCP launches a fresh Python process. Install the test ABI there through
    # the same public registry API used in the parent.
    snapshot_path = tmp_path / "abi.json"
    snapshot_path.write_text(json.dumps(plain_json_object(catalog.to_dict())), encoding="utf-8")
    (tmp_path / "sitecustomize.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from mindie_agent.sim.backends.abi_registry import parse_abi_snapshot, register_abi_snapshot\n"
        "from mindie_agent.sim.schema.json_wire import wire_mapping\n"
        "record = json.loads(Path(__file__).with_name('abi.json').read_text(encoding='utf-8'))\n"
        "register_abi_snapshot(parse_abi_snapshot(wire_mapping(record, 'abi_snapshot')))\n",
        encoding="utf-8",
    )
    distribution = tmp_path / "wave5d2_cxl-1.0.0.dist-info"
    distribution.mkdir()
    (distribution / "entry_points.txt").write_text(
        f"[mindie_agent.sim.extensions]\n{_MOTIF} = {entry_point}\n", encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    data_home = tmp_path / "mcp"
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "mindie_workflow", "arguments": {"action": "start", "workflow": "sim", "params": {
            "subcommand": "predict-step", "case": str(case_path), "phase": "decode", "tokens": 1,
            "context": 32, "sequences": 1, "scope": "model", "admission_mode": _PROBE.value, "discover_installed": True, "provider": _MOTIF,
        }},
    }}
    out = io.BytesIO()
    server = create_server(cli_host="codex", surface="workflow", data_home=data_home,
                           in_stream=io.BytesIO(json.dumps(request).encode() + b"\n"), out_stream=out,
                           enable_update_check=False, eof_drain_s=20)
    assert server.serve() == 0
    result = json.loads(out.getvalue().splitlines()[-1])["result"]
    reply = json.loads(result["content"][0]["text"])
    assert not result["isError"], reply
    assert reply["exit_code"] == 0 and reply["subcommand"] == "predict-step"
    if reply.get("truncated"):
        stored, = (data_home / "sim" / ".runs").glob("*/result.json")
        data = stored.read_bytes()
        artifact = reply["artifact"]
        assert artifact["artifact_id"] == f"artifact://{stored.parent.name}/report_json"
        assert artifact["sha256"] == sha256(data).hexdigest()
        reply = json.loads(data)
    payload = reply["payload"]
    assert payload["admission_mode"] == _PROBE.value
    assert payload["span_ms"] == sdk["span_ms"]
    assert payload["graph_id"] == cli["graph_id"]
    reported = next(row for row in payload["operators"]["items_preview"] if row["family"] == "embedding")
    embedding = next(row for row in cli["operators"] if row["family"] == "embedding")
    assert reported["ordinal"] == embedding["ordinal"]
    assert reported["implementation"] == embedding["implementation"]

    def screen_step(candidate, step):
        evaluation = evaluate_step(candidate, step, extensions=context, provider=_MOTIF)
        if step.requests:
            assert evaluation.physical_plan.sealed_leaf_programs
        else:
            assert evaluation.physical_plan.physical_plan_sha256 == plan.physical_plan_sha256
        return evaluation.evaluated_origin

    # Bracket one serialized CXL transfer using the ordinary plan's own
    # critical span. Both runs must encounter the same provider and scope.
    nominal_ms = reference.summary.step_span_ns / 1e6
    extra_ms = (receipt.summary.step_span_ns - reference.summary.step_span_ns) / 1e6
    assert 0 < extra_ms <= _DMA_MS
    for sla_ms, feasible, finalist_top_k in (
        (nominal_ms + extra_ms / 2, False, None), (nominal_ms + 2 * _DMA_MS, True, 1),
    ):
        screen, full = sweep_topologies_iter(
            case, candidates=({"tp": 1},), num_devices=1, sla_ms=sla_ms,
            context=32, output_budget=0, max_sequences_per_dp=1, two_stage=True,
            screen_step=screen_step, finalist_top_k=finalist_top_k, admission_mode=_PROBE,
        )
        assert screen["evaluation_stage"] == "b1_screen"
        assert screen["step_ms_at_b1"] == pytest.approx(sdk["span_ms"])
        assert screen["b1_sla_pass"] is feasible
        assert full["evaluation_stage"] == "full_sla"
        assert full["step_ms_at_b1"] == pytest.approx(sdk["span_ms"]), full.get("error", full.get("rejection_reason"))
        assert full["feasible"] is feasible

    _assert_pending_dma_across_restart(case, catalog, plan, op, receipt.receipt_sha256)


def _assert_pending_dma_across_restart(case, catalog, plan, op, receipt_sha256):
    registry = DefaultLeafFamilyRegistry()
    sealed = dict(plan.sealed_leaf_programs)
    kernels = tuple(kernel for _, ops in plan.kernels_by_rank for kernel in ops)
    commit = ProgramFragment(
        "commit_restored_checkpoint",
        state_effects=(StateEffect("checkpoint", "read", Slot.of(0)),
                       StateEffect("checkpoint", "write", Slot.of(1)),
                       StateEffect("checkpoint", "commit", Slot.of(1))),
    )

    def lower(kernel, hw):
        return lower_physical_kernel(
            kernel, hw, registry, sealed_leaf=Slot.of(sealed[kernel.occurrence_key])
            if kernel.occurrence_key == op.occurrence_key else Slot(),
        )

    def initialize(_rng):
        submitted = submit_iteration_plan(plan, kernels, lower)
        dma = submitted.stream_events[_DMA_EVENT]
        memory = Memory(case)
        conductor = FragmentConductor(submitted.engine, state={"checkpoint": 0}, memory=memory)
        assert memory.grant_batch(0, ({"name": "checkpoint", "tier": _CXL, "bytes": _BYTES},))
        assert memory.hold_for_async_consumer(0, "checkpoint", "dma", grant="checkpoint", event=dma)
        committed = conductor.submit(commit, after=(dma,)).event
        return RestartBindings(conductor, events=(RestartEvent("dma", dma), RestartEvent("commit", committed)))

    seed = RestartSeed(plan.physical_plan_sha256, 0, initialize)
    run = RestartRun(seed)
    run.execute(["advance", _DMA_MS / 2, ["dma"], False, None])
    assert not run.event("dma").done
    checkpoint = RestartCheckpoint.from_json(run.checkpoint().to_json())
    revision = AbiCatalogSnapshot.create(
        _ARCH, _SKU, catalog.stack_or_cann_version, catalog.entries[:1], schema_version=catalog.schema_version,
    )
    try:
        replace_abi_snapshot(revision)
        assert resolve_abi_registry().get_snapshot(_ARCH).payload_sha256 == revision.payload_sha256
        assert not run.event("dma").done
        assert evaluate_physical_plan(_registered_plan()).receipt_sha256 == receipt_sha256
        unregister_abi_snapshot(_ARCH)
        assert _ARCH not in registered_soc_archs()
        assert not run.event("dma").done
        assert evaluate_physical_plan(_registered_plan()).receipt_sha256 == receipt_sha256
        restarted = RestartRun.restore(seed, checkpoint)
        for current in (run, restarted):
            conductor = current.bindings.conductor
            memory = conductor.memory
            assert memory is not None
            assert memory.grant_readers[(0, "checkpoint")]["dma"]["event"] is current.event("dma")
            assert memory.release_grant(0, "checkpoint")
            assert not memory.grant_batch(0, ({"name": "replacement", "tier": _CXL, "bytes": _BYTES},))
            assert next(row for row in memory.storage_pool_residency() if row.pool == _CXL).resident_bytes == _BYTES
            assert conductor.engine.resources[_PORT.engine_resource_name].rate == _LINK_RATE
            assert conductor.state.committed_version("checkpoint") == Slot.of(0)
            current.execute(["advance", None, ["commit"], False, None])
            assert current.event("dma").time >= _DMA_MS
            assert current.event("commit").time == current.event("dma").time
            assert conductor.state.committed_version("checkpoint") == Slot.of(1)
            assert memory.release_grant_reader(0, "checkpoint", "dma", event=current.event("dma"))
            assert memory.grant_batch(0, ({"name": "replacement", "tier": _CXL, "bytes": _BYTES},))
            assert memory.grant_batch(0, ({"name": "device", "tier": HBM, "bytes": _BYTES},))
        assert restarted.checkpoint() == run.checkpoint()
    finally:
        if _ARCH in registered_soc_archs():
            replace_abi_snapshot(catalog)
        else:
            register_abi_snapshot(catalog)
