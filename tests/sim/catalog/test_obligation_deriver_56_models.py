# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-skip catalog matrix and source conservation at Wave 5R0 boundaries."""

from __future__ import annotations

import ast
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.sim.catalog import derive_source_ledger, load_model
from mindie_agent.sim.catalog.cache_components import layer_cache_components
from mindie_agent.sim.catalog.checkpoint_reader import (
    exact_tensor_bits,
    launch_checkpoint_inventory,
    read_safetensors_header,
)
from mindie_agent.sim.catalog.companion_drafts import COMPANION_DRAFTS
from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.catalog.loading import CONFIG_DIR
from mindie_agent.sim.catalog.obligation_deriver import (
    CheckpointManifest,
    ExpertRoute,
    ObligationDerivationContext,
    bind_logical_boundary,
)
from mindie_agent.sim.catalog.subgraph_obligations import (
    freeze_pre_contraction_demand,
    resolve_hidden_exit_publication,
    select_component_exit_publication,
)
from mindie_agent.sim.ir.bindings import (
    CacheDtypeBinding,
    DTypeCode,
    LayerQuantBinding,
    ResolvedCheckpointQuant,
    canonical_sha256,
)
from mindie_agent.sim.ir.conservation import (
    CutTensorContract,
    FullComponentStepBoundary,
    LayerSliceBoundary,
    NodeId,
    PortName,
    PublishedExitObligation,
    SafetensorsTensorName,
    SourceObligationLedger,
    StepBoundary,
    SyntheticMicroGraphBoundary,
    SyntheticSourceDecl,
    derive_source_obligation_ledger,
)
from mindie_agent.sim.ir.graph_rewriter import PortRef
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    ParallelTopology,
    SpeculativeContract,
    TensorSpec,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.model_catalog import BUILTIN_MODEL_KEYS, CATALOG_MODEL_KEYS
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

_CONFIG_FILES = tuple(sorted(CONFIG_DIR.glob("*.json")))
_DEFAULT_REQUEST = StepRequest("decode", context=127, scope="model")
_TARGET = FullComponentStepBoundary()


def _assert_digest(ledger: SourceObligationLedger) -> None:
    base = derive_source_obligation_ledger(ledger.checkpoint_id, ledger.boundary, ledger.entries)
    assert ledger.canonical_sha256 == canonical_sha256((
        base.canonical_sha256, ledger.formal_boundary, ledger.input_bindings, ledger.state_transitions,
        ledger.published_exits,
    ))
    assert len(ledger.canonical_sha256) == 64


def _assert_model(model: ModelSpec) -> None:
    is_dit = model.lowering_hints.dit_config.present
    boundary = FullComponentStepBoundary(component="dit_backbone") if is_dit else _TARGET
    parallel = ParallelSpec()
    ledger = derive_source_ledger(model, model.quant.value, parallel, _DEFAULT_REQUEST, boundary)
    assert ledger.entries
    assert ledger.formal_boundary == Slot.of(boundary)
    assert any(row.source_kind == "weight_plane" for row in ledger.input_bindings)
    assert len(ledger.published_exits) == 1
    assert bool(ledger.state_transitions) is not is_dit
    assert ledger.entries == tuple(sorted(ledger.entries, key=lambda row: row.sort_key()))
    assert len({(row.replica, row.owner_native_layer_id, row.plane_kind)
                for row in ledger.state_transitions}) == len(ledger.state_transitions)
    assert ledger == derive_source_ledger(model, model.quant.value, parallel, _DEFAULT_REQUEST, boundary)
    _assert_digest(ledger)


def test_exact_catalog_inventory_counts() -> None:
    assert len(set(BUILTIN_MODEL_KEYS)) == len(BUILTIN_MODEL_KEYS) == 64
    assert len(set(CATALOG_MODEL_KEYS)) == len(CATALOG_MODEL_KEYS) == 60
    assert len(_CONFIG_FILES) == 51
    assert set(CATALOG_MODEL_KEYS) <= set(BUILTIN_MODEL_KEYS)
    models = tuple(load_model(key) for key in BUILTIN_MODEL_KEYS)
    assert sum(model.vision.present for model in models) == 15
    assert sum(aux.mtp.present + aux.dspark.present for model in models if not model.is_standalone_draft
               for aux in model.auxiliary.entries) == 39
    assert sum(model.is_standalone_draft for model in models) == 2


@pytest.mark.parametrize("key", BUILTIN_MODEL_KEYS)
def test_builtin_model_obligations(key: str) -> None:
    model = load_model(key)
    _assert_model(model)
    if model.vision.present:
        vision = derive_source_ledger(
            model, model.quant.value, ParallelSpec(), replace(_DEFAULT_REQUEST, media_tokens_per_sequence=Slot.of(16)),
            FullComponentStepBoundary(component="vision_encoder"),
        )
        assert vision.input_bindings and vision.published_exits
        assert not vision.state_transitions
        _assert_digest(vision)
    if model.auxiliary.present and not model.is_standalone_draft:
        aux = model.auxiliary.value
        for spec in (*aux.mtp.entries, *aux.dspark.entries):
            draft = derive_source_ledger(
                model, model.quant.value, ObligationDerivationContext(draft=Slot.of(spec)), _DEFAULT_REQUEST,
                FullComponentStepBoundary(component="draft_eagle3" if spec.kind == "eagle3" else "draft_mtp"),
            )
            assert draft.input_bindings and draft.published_exits and draft.state_transitions
            _assert_digest(draft)


@pytest.mark.parametrize("key", CATALOG_MODEL_KEYS)
def test_catalog_model_obligations(key: str) -> None:
    _assert_model(load_model(key))


@pytest.mark.parametrize("path", _CONFIG_FILES, ids=lambda path: path.stem)
def test_model_config_obligations(path: Path) -> None:
    _assert_model(load_model(str(path)))


@pytest.mark.parametrize(("folded", "phase", "tokens", "history", "capacity", "written"), (
    (False, "decode", 1, 127, 131_072, 1024),
    (True, "decode", 1, 127, 69_632, 544),
    (True, "prefill", 128, 0, 69_632, 69_632),
))
def test_deepseek_v41_window_and_shared_planes(
    folded: bool, phase: str, tokens: int, history: int, capacity: int, written: int,
) -> None:
    model = load_model("deepseek-v4.1-flash")
    assert [(p.kv_owner_layer_id, p.index_k_owner_layer_id) for p in model.layer_plans[3:6]] == [(2, 2)] * 3
    request = StepRequest(phase, tokens=tokens, context=history, state_version=7)
    env = ObligationDerivationContext(folded_mqsmla=folded, cache_block_tokens=Slot.of(128))
    ledger = derive_source_ledger(model, model.quant.value, env, request, _TARGET)
    transitions = {(t.owner_native_layer_id, t.plane_kind): t for t in ledger.state_transitions}
    for plane in ("kv_latent", "dsa_index"):
        assert (2, plane) in transitions
        for layer in (3, 4, 5):
            assert (layer, plane) not in transitions
            read = [b for b in ledger.input_bindings if b.consumer_layer_exec_idx == Slot.of(layer) and b.plane_kind == plane
                    and b.source_id.value.endswith(f".layer2.{plane}")]
            assert len(read) == 1 and read[0].read_version == 8
    for layer in (3, 4, 5):
        transition = transitions[layer, "local_window_kv"]
        assert (transition.resident_capacity_bytes, transition.invocation_write_bytes) == (capacity, written)
        assert (transition.version_from, transition.version_to) == (7, 8)
        if not folded:
            assert capacity == layer_cache_components(model, model.layer_plans[layer], env.parallel, 128)["window"]


def test_kimi_uses_native_layer_coordinates_on_weights_and_state() -> None:
    model = load_model("kimi-k3")
    assert model.layer_plans[0].native_layer_id == 1
    ledger = derive_source_ledger(model, model.quant.value, ParallelSpec(), _DEFAULT_REQUEST, LayerSliceBoundary())
    weights = [b for b in ledger.input_bindings if b.source_kind == "weight_plane"]
    assert weights
    assert all(b.consumer_layer_exec_idx == Slot.of(0) and b.consumer_native_layer_id == Slot.of(1) for b in weights)
    assert all(isinstance(b.source_id, SafetensorsTensorName) and b.source_id.value.startswith("model.layers.1.")
               for b in weights)
    assert {t.owner_native_layer_id for t in ledger.state_transitions} == {1}
    assert {t.plane_kind for t in ledger.state_transitions} == {"ssm", "conv"}


def test_sparse_eplb_distinguishes_ordered_logical_experts_and_runtime_copies() -> None:
    model = load_model("deepseek-v4.1-flash")
    parallel = ParallelSpec(tp=2, ep=2, redundant_experts_per_rank=2)
    layer = model.layer_plans[0]
    layout = expert_slot_plan(layer, parallel)
    assert tuple(expert for ids in layout.expert_ids_by_rank for expert in ids)[layer.num_experts] == 0
    cut = LayerSliceBoundary()

    def ledger(experts: tuple[int, ...], slots: tuple[int, ...]) -> SourceObligationLedger:
        env = ObligationDerivationContext(parallel, expert_routes=(ExpertRoute(0, experts, slots),))
        return derive_source_ledger(model, model.quant.value, env, _DEFAULT_REQUEST, cut)

    a, b = ledger((0, 1), (layer.num_experts, 1)), ledger((0, 2), (layer.num_experts, 2))
    reordered = ledger((1, 0), (1, layer.num_experts))
    base = ledger((0, 1), (0, 1))
    assert len({item.canonical_sha256 for item in (a, b, reordered, base)}) == 4
    assert a.entries == reordered.entries == base.entries
    for item, ids in ((a, ((0, layer.num_experts), (1, 1))), (b, ((0, layer.num_experts), (2, 2)))):
        gates = tuple(row for row in item.input_bindings if row.consumer_role == "expert_gate" and row.plane_kind == "payload")
        assert tuple(row.consumer_port.value for row in gates) == tuple(
            f"weight.expert{expert}.slot{slot}.{i}" for i, (expert, slot) in enumerate(ids)
        )
        assert tuple(row.source_id.value.split(".")[4] for row in gates) == tuple(str(expert) for expert, _ in ids)
    with pytest.raises(ModelingError, match="source_expert_slot_mismatch"):
        ledger((1,), (layer.num_experts,))


def test_uniform_ep_binds_the_complete_expert_axis_once_per_checkpoint_tensor() -> None:
    model = load_model("qwen3-30b-a3b")
    layer = next(plan for plan in model.layer_plans if plan.num_experts)
    ledger = derive_source_ledger(model, model.quant.value, ParallelSpec(tp=4, ep=4), _DEFAULT_REQUEST, _TARGET)
    gates = tuple(row for row in ledger.input_bindings if row.consumer_role == "expert_gate"
                  and row.plane_kind == "payload" and row.consumer_layer_exec_idx == Slot.of(layer.index))
    assert len(gates) == 1
    assert gates[0].composed_bit_map.domain_shape[0] == layer.num_experts
    _assert_digest(ledger)


def test_layer_slice_uses_cut_geometry_and_reads_external_plane_owner() -> None:
    model = load_model("deepseek-v4.1-flash")
    shape = (1, model.hidden_size)
    entry = CutTensorContract(PortName("entry_hidden"), DTypeCode.BF16, shape, "nd")
    exit_cut = CutTensorContract(PortName("exit_hidden"), DTypeCode.BF16, shape, "nd")
    boundary = LayerSliceBoundary(exec_layer_start=3, exec_layer_end=6, entry_cut=entry, exit_cut=exit_cut)
    ledger = derive_source_ledger(model, model.quant.value, ParallelSpec(), _DEFAULT_REQUEST, boundary)
    assert {b.consumer_layer_exec_idx.value for b in ledger.input_bindings if b.source_kind == "weight_plane"} == {3, 4, 5}
    assert any(b.consumer_port == entry.cut_port and b.source_kind == "ephemeral_cut"
               and b.composed_bit_map.domain_shape == shape for b in ledger.input_bindings)
    assert ledger.published_exits[0].exit_port == exit_cut.cut_port
    assert ledger.published_exits[0].logical_shape == exit_cut.shape
    assert all(t.owner_native_layer_id != 2 for t in ledger.state_transitions)
    assert any(b.source_id.value.endswith(".layer2.kv_latent") for b in ledger.input_bindings)
    with pytest.raises(ModelingError, match="source_cut_tensor_contract_mismatch"):
        derive_source_ledger(model, model.quant.value, ParallelSpec(), _DEFAULT_REQUEST,
                             replace(boundary, entry_cut=replace(entry, shape=(1, 2))))


def test_synthetic_micro_graph_declares_bit_maps_and_exits() -> None:
    model = load_model("llama-3.1-8b")
    packed = SyntheticSourceDecl(SafetensorsTensorName("packed.weight"), "weight_plane", "payload", DTypeCode.INT4, (3,))
    external = SyntheticSourceDecl(NodeId("external"), "step_input", "payload", DTypeCode.BF16, (1, 3))
    exit = PublishedExitObligation(NodeId("reduce"), PortName("out"), DTypeCode.BF16, ())
    boundary = SyntheticMicroGraphBoundary(declared_sources=(packed, external), declared_exits=(exit,))
    ledger = derive_source_ledger(model, EMPTY_SLOT, ParallelSpec(), _DEFAULT_REQUEST, boundary)
    assert ledger.input_bindings[0].composed_bit_map.bit_offset((2,)) == 8
    assert ledger.published_exits == (exit,)
    assert ledger.state_transitions == ()
    assert tuple(entry.kind for entry in ledger.entries) == ("weight", "commit_output")
    _assert_digest(ledger)


def test_full_component_stage_and_replica_geometry() -> None:
    model = load_model("llama-3.1-8b")
    parallel = ParallelSpec(pp=2, dp=2)
    views = (
        (0, (RequestView.create("a", 4, 96, True, "prefill"),)),
        (1, (RequestView.create("b", 2, 256, True, "prefill"),)),
    )
    request = StepRequest("prefill", tokens=4, scope="model", requests_by_replica=views)
    ledger = derive_source_ledger(model, model.quant.value, parallel, request, FullComponentStepBoundary(stage_end=2))
    assert tuple(e.logical_shape for e in ledger.published_exits) == ((4, model.vocab_size), (2, model.vocab_size))
    assert {b.consumer_stage for b in ledger.input_bindings if b.consumer_role == "embedding"} == {0}
    stage = derive_source_ledger(model, model.quant.value, parallel, request,
                                 FullComponentStepBoundary(stage_start=1, stage_end=2))
    assert all(b.consumer_stage == 1 for b in stage.input_bindings)
    assert all(t.owner_native_layer_id >= model.layers // 2 for t in stage.state_transitions)
    counts = StepRequest("decode", sequences=(0, 3), scope="model")
    asymmetric = derive_source_ledger(model, model.quant.value, parallel, counts,
                                      FullComponentStepBoundary(stage_end=2))
    assert {b.consumer_replica for b in asymmetric.input_bindings} == {1}
    assert asymmetric.published_exits[0].logical_shape == (3, model.vocab_size)


@pytest.mark.parametrize("key", ["llama-3.1-8b", "deepseek-v4.1-flash", "qwen4-35b-a3b"])
def test_hidden_exit_uses_residual_stream_width_before_the_head(key: str) -> None:
    model = load_model(key)
    width = model.hidden_size
    tail = model.layer_plans[-1]
    if key != "llama-3.1-8b":
        assert tail.hyper_connections and tail.hc_mult > 1
        width *= tail.hc_mult
    request = StepRequest("prefill", tokens=3, scope="body")
    body = derive_source_ledger(model, model.quant.value, ParallelSpec(), request, _TARGET)
    assert body.published_exits[0].exit_port == PortName("hidden_states")
    assert body.published_exits[0].logical_shape == (3, width)
    entry, = (b for b in body.input_bindings if b.consumer_role == "entry")
    assert entry.consumer_port == PortName("hidden_states")
    assert entry.composed_bit_map.domain_shape == (3, model.hidden_size)

    unsampled = RequestView.create("part", 3, 0, False, "prefill")
    model_request = replace(request, scope="model", requests=(unsampled,))
    residual = derive_source_ledger(model, model.quant.value, ParallelSpec(), model_request, _TARGET)
    assert residual.published_exits == body.published_exits
    tokens, = (b for b in residual.input_bindings if b.consumer_role == "entry")
    assert tokens.consumer_port == PortName("input_ids")
    assert tokens.composed_bit_map.domain_shape == (3,)
    assert any(b.consumer_role == "embedding" for b in residual.input_bindings)
    assert not any(b.consumer_role in {"lm_head", "final_norm", "hc_head_norm"} for b in residual.input_bindings)


def test_hidden_exit_matches_the_next_pipeline_stage_input() -> None:
    model = load_model("deepseek-v4.1-flash")
    parallel = ParallelSpec(pp=2)
    left = derive_source_ledger(model, model.quant.value, parallel, _DEFAULT_REQUEST, _TARGET)
    right = derive_source_ledger(
        model, model.quant.value, parallel, _DEFAULT_REQUEST, FullComponentStepBoundary(stage_start=1, stage_end=2),
    )
    entry, = (b for b in right.input_bindings if b.consumer_role == "entry")
    first_stage_tail = model.layer_plans[(model.layers - 1) // 2]
    assert first_stage_tail.hyper_connections and first_stage_tail.hc_mult > 1
    assert left.published_exits[0].logical_shape == (1, model.hidden_size * first_stage_tail.hc_mult)
    assert entry.composed_bit_map.domain_shape == left.published_exits[0].logical_shape
    assert right.published_exits[0].logical_shape == (1, model.vocab_size)


def test_hidden_exit_and_head_obligations_are_per_replica() -> None:
    model = load_model("llama-3.1-8b")
    views = (
        (0, (RequestView.create("sample", 4, 0, True, "prefill"),)),
        (1, (RequestView.create("chunk", 3, 0, False, "prefill"),)),
    )
    request = StepRequest("prefill", tokens=4, scope="model", requests_by_replica=views)
    ctx = ObligationDerivationContext(ParallelSpec(dp=2), sample_prefill_logits=True)
    ledger = derive_source_ledger(model, model.quant.value, ctx, request, _TARGET)
    assert [(e.exit_port.value, e.logical_shape) for e in ledger.published_exits] == [
        ("logits", (1, model.vocab_size)), ("hidden_states", (3, model.hidden_size)),
    ]
    assert {b.consumer_replica for b in ledger.input_bindings if b.consumer_role == "lm_head"} == {0}
    assert {b.consumer_replica for b in ledger.input_bindings if b.consumer_role == "embedding"} == {0, 1}


@pytest.mark.parametrize("query_rows", [1, 4])
def test_hidden_exit_counts_speculative_rows_once(query_rows: int) -> None:
    model = load_model("llama-3.1-8b")
    view = RequestView.create("verify", query_rows, 128, True, "decode", draft_proposal_tokens=3)
    request = StepRequest("decode", tokens=query_rows, scope="body", requests=(view,))
    ledger = derive_source_ledger(model, model.quant.value, ParallelSpec(), request, _TARGET)
    entry, = (b for b in ledger.input_bindings if b.consumer_role == "entry")
    assert entry.composed_bit_map.domain_shape == (4, model.hidden_size)
    assert ledger.published_exits[0].logical_shape == (4, model.hidden_size)


def _exit_node(name: str, *outputs: TensorSpec) -> LogicalOpNode:
    return LogicalOpNode(
        op_id=name, semantic_kind="add", layer_idx=0, role="prefill", quant_role="none",
        logical_inputs=(), logical_outputs=outputs, data_deps=(), control_deps=(),
    )


@pytest.mark.parametrize("body", [True, False])
def test_hidden_binding_uses_the_declared_rank_and_port_even_with_same_shape_decoys(body: bool) -> None:
    model = load_model("llama-3.1-8b")
    active = RequestView.create("actual", 2, 0, body, "prefill")
    pad = RequestView.create("padding", 1, 0, False, "prefill", padding=True)
    request = StepRequest(
        "prefill", tokens=2, scope="body" if body else "model",
        requests_by_replica=((0, (active,)), (1, (pad,))),
    )
    ctx = ObligationDerivationContext(ParallelSpec(dp=2))
    quant = ResolvedCheckpointQuant(
        model.name, EMPTY_SLOT, (),
        CacheDtypeBinding(DTypeCode.BF16, EMPTY_SLOT, EMPTY_SLOT, DTypeCode.FP32, DTypeCode.BF16, False, "ND", "none"),
    )
    shape = (2, model.hidden_size)
    # Sharing a name prefix must not let a sibling satisfy the published port.
    hidden = TensorSpec("picked.residual.valid", shape, DTypeCode.BF16, 4 * model.hidden_size)
    decoy = replace(hidden, name="picked.residual")
    producer = _exit_node("picked", decoy, hidden)
    other = replace(decoy, name="residual")
    ranks = ((0, (producer, _exit_node("trailing", other))), (1, (_exit_node("padding", other),)))
    graph = LogicalModelGraph(
        model.name, quant, ParallelTopology(1, 2, 1, 1, False), "prefill", "colocated", 1, 2, 0,
        SpeculativeContract("none", 0, 1.0), ranks,
    )
    source = PortRef(NodeId("picked"), PortName("residual.valid"))
    bound = bind_logical_boundary(graph, model, ctx, request, _TARGET, hidden_outputs={0: source})
    assert bound.published_outputs == (
        ((0, "picked"), "picked.residual.valid", "target.replica0.stage0.exit", "hidden_states", shape),
    )
    assert bound.nodes_by_rank[0][1][0].logical_outputs == (decoy, hidden)
    assert bound.boundary_roots == ((0, "picked"),)
    assert graph.published_outputs == ()
    frozen = freeze_pre_contraction_demand(
        bound, bound.nodes_by_rank, die_by_replica_stage={(0, 0): 0, (1, 0): 1},
    )
    demand, = (e for e in frozen.entries if e.required_payload_bytes)
    assert demand.semantic_role == "picked:exit:residual.valid"
    assert demand.bound_output_port == ""
    for refs in ({}, {1: source}, {0: source, 1: source}):
        with pytest.raises(ModelingError, match="source_hidden_exit_replicas_mismatch"):
            bind_logical_boundary(graph, model, ctx, request, _TARGET, hidden_outputs=refs)


def test_hidden_publication_rejects_stale_ambiguous_or_unmaterialized_ports() -> None:
    hidden = TensorSpec("residual", (2, 8), DTypeCode.BF16, 32)
    node = _exit_node("owner", hidden)
    source = PortRef(NodeId("owner"), PortName("residual"))
    for nodes, reason in (
        ((replace(node, op_id="other"),), "source_hidden_exit_producer_not_unique"),
        ((node, node), "source_hidden_exit_producer_not_unique"),
        ((replace(node, stage=1),), "source_hidden_exit_owner_mismatch"),
        ((replace(node, role="draft"),), "source_hidden_exit_owner_mismatch"),
        ((_exit_node("owner", replace(hidden, name="other")),), "source_exit_port_not_unique"),
        ((_exit_node("owner", hidden, replace(hidden, name="owner.residual")),), "source_exit_port_not_unique"),
        ((_exit_node("owner", replace(hidden, shape=(16,))),), "source_exit_geometry_mismatch"),
        ((_exit_node("owner", replace(hidden, shape=(4, 8), logical_bytes=64)),), "source_exit_geometry_mismatch"),
        ((_exit_node("owner", replace(hidden, logical_bytes=16)),), "source_exit_geometry_mismatch"),
        ((_exit_node("owner", replace(hidden, dtype=DTypeCode.FP16)),), "source_hidden_exit_dtype_mismatch"),
    ):
        with pytest.raises(ModelingError, match=reason):
            resolve_hidden_exit_publication(
                nodes, source, stage=0, dtype=DTypeCode.BF16, exit_shape=hidden.shape, exit_id="component.exit",
            )


def test_component_exit_requires_a_unique_declared_producer() -> None:
    output = TensorSpec("out", (2, 8), DTypeCode.BF16, 32)
    decoy = _exit_node("decoy", output)
    owner = replace(_exit_node("image", output), is_component_exit=True)
    port = PortName("media_features")
    assert select_component_exit_publication(
        (owner, decoy), port, output.shape, draft=False, exit_id="vision.exit",
    ) == (0, output)
    for nodes in ((decoy,), (owner, replace(decoy, is_component_exit=True))):
        with pytest.raises(ModelingError, match="source_component_exit_not_unique"):
            select_component_exit_publication(nodes, port, output.shape, draft=False, exit_id="vision.exit")


def test_native_draft_and_companion_eagle3_components() -> None:
    mtp_target = load_model("qwen3.5-27b")
    eagle_target = load_model("qwen3-32b")
    checkpoint = "angelslim/qwen3-32b_eagle3"
    draft = COMPANION_DRAFTS[checkpoint].bind(eagle_target, checkpoint)
    mtp = derive_source_ledger(mtp_target, mtp_target.quant.value, ParallelSpec(), _DEFAULT_REQUEST,
                               FullComponentStepBoundary(component="draft_mtp"))
    eagle = derive_source_ledger(
        eagle_target, eagle_target.quant.value, ObligationDerivationContext(draft=Slot.of(draft)), _DEFAULT_REQUEST,
        FullComponentStepBoundary(component="draft_eagle3"),
    )
    assert [b.consumer_port.value for b in mtp.input_bindings if b.source_kind == "step_input"] == ["target_features"]
    assert [b.consumer_port.value for b in eagle.input_bindings if b.source_kind == "step_input"] == ["target_features"]
    assert mtp.state_transitions and eagle.state_transitions
    assert eagle.checkpoint_id == checkpoint
    assert eagle.published_exits[0].logical_shape == (1, draft.vocab_size)
    assert any(b.consumer_role == "draft_output_head" for b in eagle.input_bindings)


def test_vision_and_dit_do_not_write_autoregressive_cache() -> None:
    vision = load_model("qwen3.5-27b")
    vision_ledger = derive_source_ledger(
        vision, vision.quant.value, ParallelSpec(), replace(_DEFAULT_REQUEST, media_tokens_per_sequence=Slot.of(16)),
        FullComponentStepBoundary(component="vision_encoder"),
    )
    assert any(b.consumer_role == "vision_patch" for b in vision_ledger.input_bindings)
    assert vision_ledger.published_exits[0].logical_shape == (16, vision.vision.value.out_hidden_size)
    dit = load_model("hunyuan-video-dit")
    dit_ledger = derive_source_ledger(dit, dit.quant.value, ParallelSpec(), _DEFAULT_REQUEST,
                                     FullComponentStepBoundary(component="dit_backbone"))
    assert {"img.qkv", "txt.qkv", "noise_prediction"} <= {b.consumer_role for b in dit_ledger.input_bindings}
    assert dit_ledger.published_exits[0].exit_port == PortName("noise_prediction")
    assert not vision_ledger.state_transitions and not dit_ledger.state_transitions


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_dit_component_exit_merges_cfg_branches_once_per_latent(scale: int) -> None:
    model = load_model("hunyuan-video-dit")
    width = model.lowering_hints.dit_config.value.latent_width()
    boundary = FullComponentStepBoundary(component="dit_backbone")
    ctx = ObligationDerivationContext(ParallelSpec(dp=2), denoise_cfg_scale=scale)
    request = StepRequest("denoise_step", tokens=256, sequences=(scale, 2 * scale), scope="model")
    ledger = derive_source_ledger(model, model.quant.value, ctx, request, boundary)
    entries = tuple(b for b in ledger.input_bindings if b.consumer_role == "entry")
    assert tuple(b.composed_bit_map.domain_shape for b in entries) == ((256 * scale, width), (512 * scale, width))
    assert tuple(e.logical_shape for e in ledger.published_exits) == ((256, width), (512, width))
    assert all(e.exit_port == PortName("noise_prediction") for e in ledger.published_exits)


def test_dit_component_exit_rejects_incomplete_cfg_groups_on_each_replica() -> None:
    model = load_model("hunyuan-video-dit")
    boundary = FullComponentStepBoundary(component="dit_backbone")
    with pytest.raises(ModelingError, match="source_denoise_cfg_scale_invalid"):
        ObligationDerivationContext(denoise_cfg_scale=0)
    ctx = ObligationDerivationContext(ParallelSpec(dp=2), denoise_cfg_scale=2)
    request = StepRequest("denoise_step", tokens=256, sequences=(1, 3), scope="model")
    with pytest.raises(ModelingError, match="source_denoise_cfg_incomplete_group"):
        derive_source_ledger(model, model.quant.value, ctx, request, boundary)
    views = tuple(RequestView.create(str(n), n, 0, False, "denoise_step") for n in (255, 256))
    with pytest.raises(ModelingError, match="source_denoise_cfg_incomplete_group"):
        derive_source_ledger(model, model.quant.value, ctx, replace(request, requests=views), boundary)


def _write_header(path: Path, entries: dict[str, tuple[str, tuple[int, ...], tuple[int, int]]]) -> None:
    header = json.dumps({name: {"dtype": dtype, "shape": shape, "data_offsets": offsets}
                         for name, (dtype, shape, offsets) in entries.items()}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(max(end for _, _, (_, end) in entries.values())))


@pytest.mark.parametrize(("dtype", "shape", "offsets", "expected_bits"), (
    ("F32", (2,), (0, 4), 64),
    ("F4", (3,), (0, 1), 12),
    ("I4", (3,), (0, 3), 12),
))
def test_corrupt_safetensors_span_rejected_at_parse_and_inventory(
    tmp_path: Path, dtype: str, shape: tuple[int, ...], offsets: tuple[int, int], expected_bits: int,
) -> None:
    path = tmp_path / "model.safetensors"
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    _write_header(path, {"model.layers.1.self_attn.q_proj.weight": (dtype, shape, offsets)})
    assert exact_tensor_bits(shape, dtype) == expected_bits
    with pytest.raises(ModelingError, match=f"expected_bits={expected_bits}"):
        read_safetensors_header(path)
    with pytest.raises(ModelingError, match=f"expected_bits={expected_bits}"):
        launch_checkpoint_inventory(tmp_path, required_weight_dtypes=())


@pytest.mark.parametrize("dtype", ("F4", "FP4", "INT4", "UINT4", "I4", "U4", "NF4", "E2M1"))
def test_packed_safetensors_allow_exact_final_byte_padding(tmp_path: Path, dtype: str) -> None:
    path = tmp_path / "model.safetensors"
    _write_header(path, {
        "packed.weight": (dtype, (3,), (0, 2)),
        "scalar.weight": ("F32", (), (2, 6)),
        "empty.weight": ("F32", (0, 74), (6, 6)),
    })
    assert exact_tensor_bits((3,), dtype) == 12
    assert read_safetensors_header(path).total_tensor_bytes == 6


def test_manifest_uses_real_native_tensor_names_shapes_and_bit_strides(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    name = "model.layers.1.self_attn.q_proj.weight"
    scale = "model.layers.1.self_attn.q_proj.weight_scale"
    _write_header(path, {
        name: ("F4", (2, 3), (0, 3)),
        scale: ("F32", (2,), (3, 11)),
        "model.layers.2.self_attn.q_proj.weight": ("F32", (2,), (11, 19)),
    })
    manifest = CheckpointManifest("kimi-local", read_safetensors_header(path).tensors)
    model = load_model("kimi-k3")
    boundary = LayerSliceBoundary()
    ledger = derive_source_ledger(model, Slot.of(manifest), ParallelSpec(), _DEFAULT_REQUEST, boundary)
    assert ledger.checkpoint_id == "kimi-local"
    actual = {b.source_id.value: b for b in ledger.input_bindings if b.source_kind == "weight_plane"}
    assert actual.keys() == {name, scale}
    assert actual[name].composed_bit_map.stride_bits == (12, 4)
    assert actual[name].composed_bit_map.bit_offset((1, 2)) == 20
    assert actual[scale].plane_kind == "scale"
    assert all(b.consumer_native_layer_id == Slot.of(1) for b in actual.values())
    assert ledger == derive_source_ledger(model, replace(manifest, tensors=tuple(reversed(manifest.tensors))),
                                         ParallelSpec(), _DEFAULT_REQUEST, boundary)


def test_resolved_quant_and_legacy_boundary_inputs() -> None:
    model = load_model("llama-3.1-8b")
    quant = ResolvedCheckpointQuant(
        model.name, Slot.of("resolved/test"),
        (LayerQuantBinding(0, "fp32", "fp32", "bf16", "bf16", DTypeCode.BF16, "hf_config"),),
        CacheDtypeBinding(DTypeCode.BF16, EMPTY_SLOT, EMPTY_SLOT, DTypeCode.FP32, DTypeCode.BF16, False, "ND", "none"),
    )
    legacy = StepBoundary("decode", 1, 127, 1, "model", ("logits",))
    ledger = derive_source_ledger(model, quant, legacy, _DEFAULT_REQUEST, legacy)
    assert ledger.checkpoint_id == "resolved/test"
    assert ledger.boundary == legacy
    assert any(b.consumer_layer_exec_idx == Slot.of(0) and b.source_kind == "weight_plane"
               and b.composed_bit_map.elem_bits == 32 for b in ledger.input_bindings)
    legacy_unspecified = StepBoundary("decode", 1, 127, 1, "model")
    assert derive_source_ledger(model, quant, legacy_unspecified, _DEFAULT_REQUEST, legacy_unspecified).boundary == legacy
    mismatch = StepBoundary("decode", 2, 127, 1, "model", ("logits",))
    with pytest.raises(ModelingError, match="source_step_boundary_geometry_mismatch"):
        derive_source_ledger(model, quant, mismatch, _DEFAULT_REQUEST, mismatch)


def test_transitive_ast_closure_excludes_frontend_imports() -> None:
    root = CONFIG_DIR.parents[3]
    forbidden = tuple(f"mindie_agent.sim.{name}" for name in
                      ("prediction", "hub", "rewrite", "optimization", "public", "export", "cli"))
    visited: set[str] = set()
    pending = ["mindie_agent.sim.catalog.obligation_deriver"]
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        assert not any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden), name
        path = root.joinpath(*name.split("."))
        package = name if path.is_dir() else name.rpartition(".")[0]
        file = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        if not file.is_file():
            continue
        if not path.is_dir():
            pending.append(package)
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                target = (importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                          if node.level else node.module)
                assert target is not None
                names = (target, *(f"{target}.{alias.name}" for alias in node.names))
            else:
                continue
            pending.extend(imported for imported in names if imported.startswith("mindie_agent."))
    assert "mindie_agent.sim.catalog.weights" in visited
    assert "mindie_agent.sim.ir.conservation" in visited
