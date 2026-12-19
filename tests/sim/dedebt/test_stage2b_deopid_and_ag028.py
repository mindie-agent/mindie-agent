# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 2B regression tests for prediction/sharding op_id elimination, AG027/AG028 governance, and bijective renaming invariance."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.frontend.driver import build_logical_graph, compile_logical_step
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import NodeId
from mindie_agent.sim.ir.conservation import admit_logical_graph, derive_directed_port_edges
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.execution.layer_runs import (
    body_layer_key_logical,
    is_target_body_node_logical,
)
from mindie_agent.sim.prediction.semantic_regions import build_semantic_regions_logical
from mindie_agent.sim.prediction.sharding import local_tp
from mindie_agent.sim.prediction.structure_subgraph_abi import _is_draft_scope_op
from mindie_agent.sim.resolve.deployment import deployment_primitives
from scripts.ci.sim._arch_governance_ratchet import (
    AG027_MAX_OP_ID_STRING_MATCH,
    AG027_MAX_OP_ID_STRING_MATCH_BY_FILE,
    ALL_RATCHET_RULES,
    RULE_AG027,
    RULE_AG028,
    RatchetCeilings,
    check_ratchet_gates,
    check_ratchet_profiles,
)

pytestmark = pytest.mark.tier0

_REPO_ROOT = Path(__file__).resolve().parents[3]

_OWNED_PREDICTION_MODULES: frozenset[str] = frozenset({
    "mindie_agent/sim/prediction/execution/layer_runs.py",
    "mindie_agent/sim/prediction/graph_analysis.py",
    "mindie_agent/sim/prediction/semantic_regions.py",
    "mindie_agent/sim/prediction/sharding/local_tp.py",
    "mindie_agent/sim/prediction/sharding/sequence_parallel.py",
    "mindie_agent/sim/prediction/sharding/context_parallel.py",
    "mindie_agent/sim/prediction/sharding/ports_helpers.py",
    "mindie_agent/sim/prediction/sharding/ports_geometry.py",
    "mindie_agent/sim/prediction/sharding/ports_projection.py",
    "mindie_agent/sim/prediction/structure_graph.py",
    "mindie_agent/sim/prediction/structure_subgraph_abi.py",
    "mindie_agent/sim/prediction/transforms.py",
    "mindie_agent/sim/prediction/operators/triton/profiles.py",
})

_CLEAN_FRONTEND_MODULES: frozenset[str] = frozenset({
    "mindie_agent/sim/frontend/attn_gqa.py",
    "mindie_agent/sim/frontend/attn_linear.py",
    "mindie_agent/sim/frontend/attn_mla.py",
    "mindie_agent/sim/frontend/attn_mla_cache.py",
    "mindie_agent/sim/frontend/attn_mla_indexer.py",
    "mindie_agent/sim/frontend/diffusion.py",
    "mindie_agent/sim/frontend/ffn_moe.py",
    "mindie_agent/sim/frontend/ffn_moe_comm.py",
    "mindie_agent/sim/frontend/ffn_quant.py",
    "mindie_agent/sim/frontend/modes.py",
    "mindie_agent/sim/frontend/quantization.py",
    "mindie_agent/sim/frontend/speculation.py",
    "mindie_agent/sim/frontend/speculation_cache.py",
    "mindie_agent/sim/frontend/speculation_verify.py",
    "mindie_agent/sim/frontend/spmd.py",
})

_WAIVER_CLEARED_MODULES: frozenset[str] = frozenset({
    "mindie_agent/sim/frontend/ffn_moe.py",
    "mindie_agent/sim/frontend/diffusion.py",
    "mindie_agent/sim/ir/graph_rewriter.py",
    "mindie_agent/sim/ir/conservation.py",
    "mindie_agent/sim/prediction/network/analysis.py",
    "mindie_agent/sim/schema/step.py",
})

_BOUNDARY_OP_IDS: frozenset[str] = frozenset({
    "iteration_input",
    "analysis_input",
    "graph_input",
    "graph_output",
    "step_input",
    "step_output",
    "embed",
    "lm_head",
    "logits",
    "logits_gather",
    "logits_vocab_gather",
    "final_norm",
    "sample",
})

_DECOY_SUBSTRINGS: tuple[str, ...] = (
    ".router",
    ".kv_a",
    "draft.",
    "vision.",
    ".expert_",
    ".o_proj",
    ".gate_up",
)

_NODE_ID_FIELDS: frozenset[str] = frozenset({
    "op_id",
    "producer",
    "predecessor",
    "rewritten_from",
    "alias_of",
    "activation_producer",
    "payload_producer",
    "topk_ids_producer",
    "mc2_active_mask_producer",
    "activation_scale_producer",
    "group_list_producer",
    "inverse_index_producer",
    "src_op",
    "dst_op",
    "source_id",
    "producer_op_id",
    "consumer_op_id",
    "absorbed_by_fused_op_id",
})

_NODE_ID_SEQ_FIELDS: frozenset[str] = frozenset({
    "data_deps",
    "control_deps",
    "member_ids",
    "op_ids",
    "members",
    "fused_members",
    "absorbed_source_ops",
    "replaced_occurrences",
})


def _map_op_id(op_map: Mapping[str, str], value: str) -> str:
    if (mapped := op_map.get(value)) is not None:
        return mapped
    return value


def _is_boundary_node(node: LogicalOpNode) -> bool:
    return bool(
        node.source_boundary
        or node.declares_component_exit
        or node.published_call_output_port.present
        or node.op_id in _BOUNDARY_OP_IDS
        or "iteration_input" in node.op_id
        or node.semantic_kind in {"embedding", "sampling"}
    )


def _remap_ir_value(val: object, op_map: Mapping[str, str], field_name: str = "") -> object:
    if isinstance(val, Slot):
        return Slot.of(_remap_ir_value(val.value, op_map, field_name)) if val.present else val
    if isinstance(val, NodeId):
        return NodeId(_map_op_id(op_map, val.value))
    if isinstance(val, str):
        if field_name in _NODE_ID_FIELDS or field_name in _NODE_ID_SEQ_FIELDS:
            return _map_op_id(op_map, val)
        return val
    if isinstance(val, tuple):
        if field_name == "input_producers":
            return tuple((idx, _map_op_id(op_map, prod), port) for idx, prod, port in val)
        if field_name == "source_outputs":
            return tuple(
                (_map_op_id(op_map, item[0]), *item[1:]) if isinstance(item, tuple) and item else _remap_ir_value(item, op_map)
                for item in val
            )
        if field_name in {"state_effects", "published_outputs"}:
            return tuple(((item[0], _map_op_id(op_map, item[1])), *rest) for item, *rest in val)
        return tuple(_remap_ir_value(v, op_map, field_name) for v in val)
    if is_dataclass(val) and not isinstance(val, type):
        updates: dict[str, object] = {}
        for f in fields(val):
            old_v = getattr(val, f.name)
            new_v = _remap_ir_value(old_v, op_map, f.name)
            if new_v is not old_v and new_v != old_v:
                updates[f.name] = new_v
        return replace(val, **updates) if updates else val
    return val


def _build_bijective_op_map(
    nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...],
    *,
    seed: int,
) -> dict[str, str]:
    rng = random.Random(seed)
    all_ids = sorted({
        n.op_id
        for _rank, nodes in nodes_by_rank
        for n in nodes
        if not _is_boundary_node(n)
    })
    decoys = [_DECOY_SUBSTRINGS[i % len(_DECOY_SUBSTRINGS)] for i in range(len(all_ids))]
    rng.shuffle(decoys)
    perm = list(range(len(all_ids)))
    rng.shuffle(perm)
    mapping = {
        old: f"biject_{perm[i]:04d}{decoys[i]}n{i}"
        for i, old in enumerate(all_ids)
    }
    assert len(set(mapping.values())) == len(all_ids), "op_id map must be strictly bijective"
    return mapping


def _plan_signature(plan) -> list[tuple[int, list[tuple[object, ...]]]]:
    return [
        (
            rank,
            [
                (
                    k.abi_binding.implementation_id,
                    k.abi_binding.aclnn_symbol,
                    k.abi_binding.abi_id,
                    k.family,
                    tuple((t.logical_shape, t.physical_shape, t.dtype) for t in k.inputs),
                    tuple((t.logical_shape, t.physical_shape, t.dtype) for t in k.outputs),
                )
                for k in kernels
            ],
        )
        for rank, kernels in plan.kernels_by_rank
    ]


def _write_repo_file(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _family_specs() -> list[tuple[str, sim.SimulationSpec]]:
    return [
        (
            "transformer",
            sim.SimulationSpec(
                model="qwen3-8b",
                hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
                parallel=sim.ParallelSpec(tp=4),
                opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
                expert=sim.ExpertOverrides(layers=2),
                admission_tier="structural_probe",
            ),
        ),
        (
            "gqa",
            sim.SimulationSpec(
                model="qwen3-8b",
                hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
                parallel=sim.ParallelSpec(tp=4),
                opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
                expert=sim.ExpertOverrides(layers=2),
                admission_tier="structural_probe",
            ),
        ),
        (
            "moe",
            sim.SimulationSpec(
                model="qwen3-30b-a3b",
                hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
                parallel=sim.ParallelSpec(tp=4, ep=4),
                opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
                expert=sim.ExpertOverrides(layers=2),
                admission_tier="structural_probe",
            ),
        ),
        (
            "mla",
            sim.SimulationSpec(
                model="deepseek-v3.2",
                hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
                parallel=sim.ParallelSpec(tp=4, ep=4),
                opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
                expert=sim.ExpertOverrides(layers=2),
                admission_tier="structural_probe",
            ),
        ),
        (
            "linear_kda",
            sim.SimulationSpec(
                model="kimi-k3.1",
                hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
                parallel=sim.ParallelSpec(tp=4, ep=4),
                opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
                expert=sim.ExpertOverrides(layers=2),
                admission_tier="structural_probe",
            ),
        ),
        (
            "linear_gdn",
            sim.SimulationSpec(
                model="qwen3.5-122b-a10b",
                hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
                parallel=sim.ParallelSpec(tp=4, ep=4),
                opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
                expert=sim.ExpertOverrides(layers=2),
                admission_tier="structural_probe",
            ),
        ),
        (
            "speculation_mtp",
            sim.SimulationSpec(
                model="deepseek-r1",
                hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
                parallel=sim.ParallelSpec(tp=4, ep=4),
                opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
                speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=2, acceptance_length=2.0),
                expert=sim.ExpertOverrides(layers=2),
                admission_tier="structural_probe",
            ),
        ),
    ]


@pytest.mark.case_timeout(45)
@pytest.mark.parametrize("rule", sorted(ALL_RATCHET_RULES))
def test_stage2b_zero_waiver_ratchet_and_owned_prediction_clean(rule: str) -> None:
    """Ratchet ceilings lock AG027 op_id match=0 and owned prediction/ + clean frontend files have 0 violations under zero-waiver mode."""
    assert AG027_MAX_OP_ID_STRING_MATCH == 0
    assert dict(AG027_MAX_OP_ID_STRING_MATCH_BY_FILE) == {}

    # Both default strict gate and explicit RatchetCeilings.zero() must pass repo-wide with zero waivers.
    default_hits, zero_waiver_hits = check_ratchet_profiles(
        _REPO_ROOT, (RatchetCeilings(), RatchetCeilings.zero()), rules=frozenset({rule}),
    )
    assert default_hits == []
    assert zero_waiver_hits == [], f"zero-waiver strict gate failed: {zero_waiver_hits}"
    owned_pred_hits = [v for v in zero_waiver_hits if v.path.as_posix() in _OWNED_PREDICTION_MODULES]
    clean_frontend_hits = [v for v in zero_waiver_hits if v.path.as_posix() in _CLEAN_FRONTEND_MODULES]
    waiver_cleared_hits = [v for v in zero_waiver_hits if v.path.as_posix() in _WAIVER_CLEARED_MODULES]
    assert owned_pred_hits == [], f"owned prediction modules still leak AG027: {owned_pred_hits}"
    assert clean_frontend_hits == [], f"clean frontend modules violate AG028: {clean_frontend_hits}"
    assert waiver_cleared_hits == [], f"waiver-cleared modules still leak AG027/AG028: {waiver_cleared_hits}"


def test_ag027_expanded_op_id_inference_and_abi_json_detection(tmp_path: Path) -> None:
    """Extended AG027 scanner catches split/partition/alias/regex/table lookup and _data/abi/*.json op_id keys."""
    bad_py = _write_repo_file(
        tmp_path,
        "mindie_agent/sim/prediction/bad_op_id.py",
        """from __future__ import annotations
import re

_OP_PAT = re.compile(r"router")
_ROLE_MAP = {"q_proj": "attn", "router": "moe"}
_ROLE_SET = frozenset({"kv_a", "q_a"})

def classify(node) -> str:
    oid = node.op_id
    head, _, tail = oid.partition(".")
    parts = node.op_id.split(".")
    trimmed = oid.removeprefix("draft.").removesuffix("_bias")
    leaf = oid.rsplit(".", 1)[-1]
    if _OP_PAT.search(oid) or re.match(r"draft", trimmed):
        return "hit"
    if leaf in _ROLE_SET or parts[-1] == "router":
        return _ROLE_MAP[leaf]
    return _ROLE_MAP.get(head, tail)
""",
    )
    _write_repo_file(
        tmp_path,
        "mindie_agent/sim/_data/abi/abi_schema_manifest.json",
        json.dumps({"rules": [{"f": "op_id"}, {"f": "op_leaf"}, {"f": "op_tail"}]}, indent=2),
    )
    good_py = _write_repo_file(
        tmp_path,
        "mindie_agent/sim/prediction/good_dag_index.py",
        """from __future__ import annotations

def lookup(nodes) -> list[object]:
    by_id = {n.op_id: n for n in nodes}
    out = []
    for n in nodes:
        if n.op_id == "iteration_input":
            continue
        for dep in n.data_deps:
            if dep in by_id:
                out.append(by_id[dep])
    return out
""",
    )

    hits = check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG027}))
    by_file: dict[str, list[str]] = {}
    for v in hits:
        by_file.setdefault(v.path.as_posix(), []).append(v.message)

    bad_rel = bad_py.relative_to(tmp_path).as_posix()
    good_rel = good_py.relative_to(tmp_path).as_posix()
    assert good_rel not in by_file, f"legitimate DAG indexing falsely flagged: {by_file.get(good_rel)}"
    assert "mindie_agent/sim/_data/abi/abi_schema_manifest.json" in by_file
    assert len(by_file["mindie_agent/sim/_data/abi/abi_schema_manifest.json"]) == 3
    bad_msgs = "\n".join(by_file[bad_rel])
    for expected in ("partition", "split", "removeprefix", "removesuffix", "rsplit", "_OP_PAT.search", "re.match", "_ROLE_SET", "_ROLE_MAP"):
        assert expected in bad_msgs, f"missing AG027 detection for {expected!r} in:\n{bad_msgs}"


def test_ag027_traces_dependency_ids_without_an_op_id_attribute(tmp_path: Path) -> None:
    _write_repo_file(
        tmp_path,
        "mindie_agent/sim/hub/lowering/by_edge.py",
        """def classify(node):
    sources = node.data_deps
    first = sources[0]
    for source in sources:
        if source.endswith(".kv_a"):
            return first.split(".")
    return any(edge.startswith("event:") for edge in node.control_deps)
def other(node):
    return node.data_deps[0].rsplit(".", 1)
""",
    )
    hits = check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG027}))
    messages = "\n".join(hit.message for hit in hits)
    for method in ("source.endswith", "first.split", "edge.startswith", "].rsplit"):
        assert method in messages


def test_ag027_preserves_nested_regex_aliases_and_parameter_shadowing(tmp_path: Path) -> None:
    _write_repo_file(
        tmp_path,
        "mindie_agent/sim/frontend/aliases.py",
        """import re

def outer(node):
    local = re.compile("tag")
    original = node.producer_op_id
    alias = original
    def inner():
        return local.search(alias)
    return inner()

def check(*, op_id):
    return op_id.startswith("prefix")

def display(op_id):
    op_id = get_display_text()
    return op_id.partition(":")
""",
    )
    hits = check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG027}))
    assert {v.line for v in hits} == {8, 12}


def test_ag028_behavioral_post_construct_blocks_neutral_evasion_and_allows_spec_configuration(tmp_path: Path) -> None:
    """Behavior-level AG028 intercepts neutral-named helper evasion while allowing typed pre-publication callbacks & explain normalization."""
    bad_frontend = _write_repo_file(
        tmp_path,
        "mindie_agent/sim/frontend/evasion_sample.py",
        """from __future__ import annotations
from dataclasses import replace

def _helper_adjust_nodes(nodes):
    return [replace(n, stream="alt") for n in nodes]

def _helper_inplace(nodes):
    nodes[0] = replace(nodes[0], stream="alt")

def _helper_slice_rebuild(nodes):
    nodes[:] = [replace(n, capture_mode="full") for n in nodes]

def post_emit_adjust(builder):
    emitted = builder.emit_logical_nodes(stage=0, requests=("r0",), layer_idx=0)
    emitted[0] = replace(emitted[0], stream="aux")
    return _helper_adjust_nodes(emitted)
""",
    )
    good_frontend = _write_repo_file(
        tmp_path,
        "mindie_agent/sim/frontend/single_pass_ok.py",
        """from __future__ import annotations
from dataclasses import replace

def _normalize_explain_id(value: str) -> str:
    return value.strip().replace(" ", "_")

class SinglePassEmitter:
    def __init__(self, builder) -> None:
        self.builder = builder
        self._cursor = 0
        self._nodes = []

    def configure(self, spec: SsaOpSpec) -> SsaOpSpec:
        if spec.semantic_kind == "event":
            return replace(spec, stream="ctrl")
        return spec

    def flush(self) -> None:
        emitted = self.builder.emit_logical_nodes(start=self._cursor, configure=self.configure)
        for node in emitted:
            self._nodes.append(node)
        self._cursor += len(emitted)

    def publish(self, b):
        node, = b.emit_logical_nodes(configure=self.configure)
        self._nodes.append(node)
""",
    )

    hits = check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG028}))
    bad_rel = bad_frontend.relative_to(tmp_path).as_posix()
    good_rel = good_frontend.relative_to(tmp_path).as_posix()
    bad_lines = {v.line for v in hits if v.path.as_posix() == bad_rel}
    good_hits = [v for v in hits if v.path.as_posix() == good_rel]

    assert good_hits == [], f"pre-publication configuration or explain helpers falsely flagged: {good_hits}"
    # Every evasion pattern must be caught by line: _helper_adjust_nodes (5), _helper_inplace (8), _helper_slice_rebuild (11), post_emit_adjust (15)
    assert 5 in bad_lines, f"neutral-named _helper_adjust_nodes escaped AG028: {hits}"
    assert 8 in bad_lines, f"in-place element assignment escaped AG028: {hits}"
    assert 11 in bad_lines, f"slice rebuild escaped AG028: {hits}"
    assert 15 in bad_lines, f"post-emit subscript mutation escaped AG028: {hits}"


def _ag028_sites(root: Path, *, full: bool = False) -> set[tuple[str, int]]:
    if full:
        default, hits = check_ratchet_profiles(root, (RatchetCeilings(), RatchetCeilings.zero()))
        # Check the public one-profile entry point against the same snapshot,
        # including warm hits on a failing input before the next source edit.
        assert default == hits == check_ratchet_gates(root)
    else:
        hits = check_ratchet_gates(root, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG028}))
    return {(v.path.as_posix(), v.line) for v in hits}


@pytest.mark.parametrize("full", [False, True])
def test_ag028_traces_emitted_nodes_through_imports_keywords_and_scalar_helpers(tmp_path: Path, full: bool) -> None:
    """A helper-only edit must invalidate the result at an unchanged frontend call site."""
    _write_repo_file(
        tmp_path,
        "mindie_agent/sim/frontend/source.py",
        """from ..ir import graph_rewriter as library

def build(builder):
    apply = library.collect
    values = list(builder.emit_logical_nodes())
    return apply(items=values[:])
""",
    )
    rel = "mindie_agent/sim/ir/graph_rewriter.py"
    good = """import dataclasses as dc
copy_value = dc.replace

def one(value):
    return value

def middle(values):
    return tuple(one(item) for _, item in enumerate(values))

def collect(*, items):
    return middle(tuple(items))

def unrelated(values):
    return [copy_value(value, stream="other") for value in values]
"""
    path = _write_repo_file(tmp_path, rel, good)
    assert _ag028_sites(tmp_path, full=full) == set()
    path.write_text(good.replace("return value", 'return copy_value(value, **{"stream": "aux"})'), encoding="utf-8")
    assert _ag028_sites(tmp_path, full=full) == {(rel, 5)}
    path.write_text(good, encoding="utf-8")
    assert _ag028_sites(tmp_path, full=full) == set()


def test_ag028_detects_aliased_rebuilds_and_copied_sequence_writes(tmp_path: Path) -> None:
    rel = "mindie_agent/sim/frontend/aliases.py"
    _write_repo_file(
        tmp_path,
        rel,
        """from dataclasses import replace as update
from ..ir.logical_graph import LogicalOpNode as Entry

def emit(b):
    return b.emit_logical_nodes()

def build(b):
    def convert(item):
        return update(item, capture=None)
    values = emit(b)
    return tuple(convert(x) for x in reversed(values))

def adjust(items: tuple[Entry, ...]):
    other = list(items)
    other[0] = make_new()
    del other[-1]
    other.__setitem__(0, make_new())
    return other

def rebuild(items: tuple[Entry, ...]):
    item = items[0]
    copied = item
    return update(copied, **changes)
""",
    )
    assert _ag028_sites(tmp_path) == {(rel, line) for line in (9, 15, 16, 17, 23)}


def test_ag028_follows_bound_methods_and_map_without_trusting_append_names(tmp_path: Path) -> None:
    rel = "mindie_agent/sim/frontend/indirect.py"
    _write_repo_file(
        tmp_path,
        rel,
        """import dataclasses as dc

class Collector:
    def apply(self, builder):
        values = builder.emit_logical_nodes()
        return tuple(map(self.copy, values))

    def copy(self, value):
        return dc.replace(value, **changes)

def mapper(nodes: list[LogicalOpNode]):
    return tuple(map(lambda x: dc.replace(x, **changes), nodes))

def rebuild(items: list[LogicalOpNode], target):
    output = []
    for item in items:
        target.append_finalized(other)
        output.append(dc.replace(item, stream="aux"))
    return output
""",
    )
    assert _ag028_sites(tmp_path) == {(rel, line) for line in (9, 12, 18)}


def test_ag028_protects_verified_program_and_nested_graph_aliases(tmp_path: Path) -> None:
    rel = "mindie_agent/sim/frontend/admission.py"
    helper = "mindie_agent/sim/ir/graph_rewriter.py"
    _write_repo_file(
        tmp_path,
        rel,
        """from ..ir.conservation import VerifiedLogicalProgram as Checked, admit_logical_graph as admit
from ..ir.graph_rewriter import wrap as finish

def build(raw):
    result = admit(raw)
    return finish(value=result)

def alter(program: Checked):
    duplicate = program
    object.__setattr__(duplicate, "witness_sha256", "")
    graph = duplicate.graph
    graph.nodes_by_rank = ()
    ranks = graph.nodes_by_rank
    ranks[0][1][0] = make_new()
    for _, nodes in ranks:
        for node in nodes:
            setattr(node, "stream", "aux")

def prepare(raw):
    return admit(raw), ()

def use(raw):
    program, _ = prepare(raw)
    program.graph_payload_sha256 = ""
""",
    )
    _write_repo_file(
        tmp_path,
        helper,
        """from dataclasses import replace as clone

def wrap(*, value):
    current = value
    return clone(current, graph=other)
""",
    )
    assert _ag028_sites(tmp_path) == {(helper, 5), (rel, 10), (rel, 12), (rel, 14), (rel, 17), (rel, 24)}


def test_ag028_protects_single_results_even_when_appended_immediately(tmp_path: Path) -> None:
    rel = "mindie_agent/sim/frontend/neutral.py"
    source = """from dataclasses import replace

def build(b: LogicalGraphBuilder, out):
    one, = b.emit_logical_nodes()
    out.append(replace(one, stream="x"))
    out.append(replace(b.emit_logical_nodes()[0], stream="x"))
    values = b.emit_logical_nodes()
    last = values[-1]
    last = replace(last, stream="x")
    out.append(last)
    for node in values:
        node = replace(node, stream="x")
        out.append(node)
    out.append(replace(b.nodes[0], stream="x"))
    out.append(replace(LogicalOpNode(), stream="x"))

def publish(item: LogicalOpNode, sink):
    item = replace(item, stream="x")
    sink.accept(item)
"""
    _write_repo_file(tmp_path, rel, source)
    assert _ag028_sites(tmp_path) == {
        (rel, line) for line, text in enumerate(source.splitlines(), 1) if "replace(" in text
    }


def test_ag028_allows_fresh_construction_readmission_and_dependency_fusion(tmp_path: Path) -> None:
    _write_repo_file(
        tmp_path,
        "mindie_agent/sim/frontend/source.py",
        """from dataclasses import replace
from mindie_agent.sim.ir.graph_rewriter import combine as transform

def emit(b):
    def configure(spec: SsaOpSpec):
        return replace(spec, stream="new")
    (first,) = b.emit_logical_nodes(configure=configure)
    nodes: list[LogicalOpNode] = []
    nodes.append(first)
    nodes.extend(b.emit_logical_nodes())
    return transform(nodes)

def readmit(program: VerifiedLogicalProgram, raw):
    independent = replace(program.graph, nodes_by_rank=raw)
    return admit_logical_graph(independent)

class Collector:
    def accept(self, value: LogicalOpNode):
        self.values.append(value)

def publish(items: tuple[LogicalOpNode, ...], target: Collector):
    for item in items:
        target.accept(item)
""",
    )
    helper = _write_repo_file(
        tmp_path,
        "mindie_agent/sim/ir/graph_rewriter.py",
        """from dataclasses import replace

def combine(nodes):
    by_id = {n.op_id: n for n in nodes}
    result = []
    for node in nodes:
        if node.semantic_kind == "norm" and len(node.data_deps) == 1:
            producer = by_id[node.data_deps[0]]
            if producer.semantic_kind == "add" and result and result[-1] is producer:
                result.pop()
                node = replace(node, semantic_kind="add_norm", data_deps=producer.data_deps)
        result.append(node)
    return tuple(result)
""",
    )
    assert _ag028_sites(tmp_path) == set()
    # Genuine graph work in a function must not exempt a separate postpass.
    code = helper.read_text(encoding="utf-8").replace(
        "return tuple(result)", 'return tuple(replace(n, stream="all") for n in nodes)',
    )
    helper.write_text(code, encoding="utf-8")
    assert _ag028_sites(tmp_path) == {("mindie_agent/sim/ir/graph_rewriter.py", 13)}


def test_ag028_frontend_zero_sku_arch_and_stack_pin_gate(tmp_path: Path) -> None:
    """Frontend zero SKU/arch/stack_pin gate forbids branching while preserving error diagnostic string interpolation."""
    bad_sku = _write_repo_file(
        tmp_path,
        "mindie_agent/sim/frontend/sku_branch_bad.py",
        """from __future__ import annotations

def bad_dispatch(scen, pin: StackReleasePin) -> str:
    if scen.hardware.arch_family == "A3":
        return "a3"
    if scen.hardware.hw_sku == "Ascend950":
        return "a5"
    if scen.env.stack_pin == "rc1":
        return "nightly"
    return str(pin)
""",
    )
    good_diag = _write_repo_file(
        tmp_path,
        "mindie_agent/sim/frontend/sku_diag_ok.py",
        """from __future__ import annotations

def validate_invariant(scen, explain, supported: bool) -> None:
    explain.add_node("spec:hardware.sku", "spec_field", f"hardware.sku={scen.hardware.sku}", ())
    if not supported:
        raise ValueError(f"unsupported_invariant:{scen.hardware.sku}:role={scen.serving.role}")
""",
    )

    hits = check_ratchet_gates(tmp_path, ceilings=RatchetCeilings.zero(), rules=frozenset({RULE_AG028}))
    bad_hits = [v for v in hits if v.path.as_posix() == bad_sku.relative_to(tmp_path).as_posix()]
    good_hits = [v for v in hits if v.path.as_posix() == good_diag.relative_to(tmp_path).as_posix()]

    assert good_hits == [], f"diagnostic SKU formatting falsely flagged: {good_hits}"
    bad_msgs = "\n".join(v.message for v in bad_hits)
    for token in ("arch_family", "hw_sku", "stack_pin", "StackReleasePin", "'A3'", "'a5'", "'rc1'", "'nightly'"):
        assert token in bad_msgs, f"missing SKU/arch/stack_pin check for {token}: {bad_msgs}"


@pytest.mark.parametrize(("family_name", "spec"), _family_specs())
def test_bijective_op_id_renaming_pre_binding_prediction_and_sharding_invariance(
    family_name: str,
    spec: sim.SimulationSpec,
) -> None:
    """Pre-ABI-binding bijective op_id scrambling keeps prediction/ and sharding/ semantic resolution strictly invariant."""
    scen = sim.resolve_scenario(spec)
    step = sim.resolve_step(scen, sim.DecodeRequest(bs=2, ctx=64))
    built = build_logical_graph(step, kv_pool_num_blocks=64)
    nodes = built.nodes_by_rank[0][1]
    op_map = _build_bijective_op_map((built.nodes_by_rank[0],), seed=17)
    renamed = tuple(_remap_ir_value(n, op_map) for n in nodes)

    # 1. Execution target-body vs draft layer_runs classification must not read op_id substrings.
    lr_orig = [(is_target_body_node_logical(n), body_layer_key_logical(n)) for n in nodes]
    lr_ren = [(is_target_body_node_logical(n), body_layer_key_logical(n)) for n in renamed]
    assert lr_orig == lr_ren, f"{family_name}: layer_runs invariance broken"

    # 2. Subgraph ABI draft vs target scoping must use typed IR attrs.
    draft_orig = [_is_draft_scope_op(n) for n in nodes]
    draft_ren = [_is_draft_scope_op(n) for n in renamed]
    assert draft_orig == draft_ren, f"{family_name}: structure_subgraph_abi draft check broken"

    # 3. Semantic regions grouping & boundaries must remain structurally identical.
    sr_orig = build_semantic_regions_logical(
        nodes, parallel=built.deployment.runtime.parallel, quant_plan=built.deployment.contract.quant_plan,
    )
    sr_ren = build_semantic_regions_logical(
        renamed, parallel=built.deployment.runtime.parallel, quant_plan=built.deployment.contract.quant_plan,
    )

    def _region_sig(regions, mapper: Mapping[str, str]):
        return [
            (
                reg.kind,
                reg.subgraph_kind,
                reg.scope,
                reg.stage,
                reg.layer,
                tuple(_map_op_id(mapper, x) for x in reg.op_ids),
                tuple(_map_op_id(mapper, x) for x in reg.entry_op_ids),
                tuple(_map_op_id(mapper, x) for x in reg.exit_op_ids),
            )
            for reg in regions
        ]

    assert _region_sig(sr_orig, op_map) == _region_sig(sr_ren, {}), f"{family_name}: semantic_regions invariance broken"

    # 4. Local-TP sharding must preserve op kinds, shapes, and sharding contracts.
    ltp_orig = local_tp.lower_local_projection_tp_cohort_logical(
        {0: nodes}, model=built.deployment.contract.model, runtime=built.deployment.runtime, machine=built.deployment.contract.hardware,
    )[0]
    ltp_ren = local_tp.lower_local_projection_tp_cohort_logical(
        {0: renamed}, model=built.deployment.contract.model, runtime=built.deployment.runtime, machine=built.deployment.contract.hardware,
    )[0]
    assert [
        (n.semantic_kind, n.logical_inputs, n.logical_outputs, n.sharding) for n in ltp_orig
    ] == [
        (n.semantic_kind, n.logical_inputs, n.logical_outputs, n.sharding) for n in ltp_ren
    ], f"{family_name}: local_tp sharding invariance broken"


@pytest.mark.parametrize(("family_name", "spec"), _family_specs())
def test_bijective_op_id_renaming_post_admission_abi_plan_and_predict_invariance(
    family_name: str,
    spec: sim.SimulationSpec,
) -> None:
    """Post-admission bijective op_id scrambling with decoy substrings preserves compiled ABIs, PhysicalKernelPlan, and predict latency."""
    scen = sim.resolve_scenario(spec)
    step = sim.resolve_step(scen, sim.DecodeRequest(bs=2, ctx=64))
    base = compile_logical_step(step, kv_pool_num_blocks=64)
    built_graph = base.build_result
    prim_slot = Slot.of(deployment_primitives(built_graph.step.scenario)) if deployment_primitives(built_graph.step.scenario).sku == built_graph.deployment.contract.hardware.sku else EMPTY_SLOT
    spine = CanonicalOriginSpine(built_graph.deployment, primitive_table=prim_slot, resource_fusion=True)

    base_eval = spine.evaluate(base.physical_plan, scope=built_graph.request.scope, reuse_periodic_lowering=True)
    base_sig = _plan_signature(base.physical_plan)

    op_map = _build_bijective_op_map(
        base.verified_program.graph.nodes_by_rank,
        seed=99,
    )
    assert len(op_map) > 0, f"{family_name}: expected non-boundary nodes to rename"

    renamed_graph = replace(
        base.verified_program.graph,
        nodes_by_rank=tuple(
            (rank, tuple(_remap_ir_value(n, op_map) for n in rank_nodes))
            for rank, rank_nodes in base.verified_program.graph.nodes_by_rank
        ),
        state_effects=_remap_ir_value(base.verified_program.graph.state_effects, op_map, "state_effects"),
        published_outputs=_remap_ir_value(base.verified_program.graph.published_outputs, op_map, "published_outputs"),
    )
    admitted_renamed = admit_logical_graph(
        renamed_graph,
        base.source_ledger,
        port_edges=derive_directed_port_edges(renamed_graph),
        materialized_boundary=True,
    )
    renamed_plan = spine.compile_logical_program(
        admitted_renamed,
        environment=base.environment,
        request=built_graph.request,
        request_views=dict(built_graph.request.requests_by_replica),
        resource_fusion=base.environment.feature_plan.fusions.resource_fusion,
    )
    renamed_eval = spine.evaluate(renamed_plan, scope=built_graph.request.scope, reuse_periodic_lowering=True)
    renamed_sig = _plan_signature(renamed_plan)

    assert renamed_sig == base_sig, f"{family_name}: ABI / PhysicalKernelPlan mismatch after bijective op_id renaming"
    assert renamed_eval.summary.step_span_us == base_eval.summary.step_span_us, (
        f"{family_name}: predict latency mismatch: {base_eval.summary.step_span_us} != {renamed_eval.summary.step_span_us}"
    )


def test_s2b_r1_mtp_view_semantics() -> None:
    # qwen3.5 MTP3 view nodes never inherit semantic_kind='gqa' from branch callbacks.
    s_r1 = sim.resolve_scenario(
        sim.SimulationSpec(
            model="qwen3.5-397b-a17b",
            hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
            parallel=sim.ParallelSpec(dp=2, tp=4, ep=8, pp=1),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="mxfp8", graph_capture="full"),
            speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16, max_num_batched_tokens=2048),
            expert=sim.ExpertOverrides(layers=2),
            admission_tier="structural_probe",
        ),
        enforce_production_admission=False,
    )
    compiled_r1 = compile_logical_step(sim.resolve_step(s_r1, sim.DecodeRequest(bs=4, ctx=256)), kv_pool_num_blocks=64)
    assert len(compiled_r1.physical_plan.kernels_by_rank[0][1]) > 0


def test_s2b_r2_gdn_stack_pins() -> None:
    # GDN prepare fusion activates only on nightly release, not preview/rc1.
    for pin, expect_fused in (("qwen4_preview", False), ("rc1", False), ("nightly", True)):
        s_r2 = sim.resolve_scenario(
            sim.SimulationSpec(
                model="qwen4-35b-a3b",
                hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=8),
                parallel=sim.ParallelSpec(dp=1, tp=8, ep=8, pp=1),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin),
                opt=sim.OptimizationSpec(quant="bf16", graph_capture="full"),
                workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16, max_num_batched_tokens=2048),
                expert=sim.ExpertOverrides(layers=2),
                admission_tier="structural_probe",
            ),
            enforce_production_admission=False,
        )
        assert s_r2.stack_policy_bundle.linear.supports_fused_gdn_prepare is expect_fused, pin


def test_s2b_r3_packed_mla_quant_abi() -> None:
    # ModelSlim at f76408ca resolves packed modules from uniform shard schemes.
    # These W8A8C8 Q-A and KV-A weights use one static activation tensor.
    s_r3 = sim.resolve_scenario(
        sim.SimulationSpec(
            model="glm-5.3-flash",
            hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=8),
            parallel=sim.ParallelSpec(dp=2, tp=4, ep=8, pp=1),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w8a8", kv_cache_dtype="int8", graph_capture="full", flashcomm1=True),
            speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16, max_num_batched_tokens=2048),
            expert=sim.ExpertOverrides(layers=4),
            admission_tier="structural_probe",
        ),
        enforce_production_admission=False,
    )
    compiled_r3 = compile_logical_step(sim.resolve_step(s_r3, sim.DecodeRequest(bs=4, ctx=256)), kv_pool_num_blocks=64)
    l3_abis = {k.occurrence_key[-1]: k.abi_binding.abi_id for k in compiled_r3.physical_plan.kernels_by_rank[0][1]}
    abis = dict(compiled_r3.build_result.deployment.contract.quant_plan.port_abis)
    q_a = abis["target", 3, "self_attn.q_a_proj"]
    kv_a = abis["target", 3, "self_attn.kv_a_proj_with_mqa"]
    assert q_a == kv_a
    assert q_a.weight_dtype == "int8" and q_a.activation_quant_mode == "static_per_tensor"
    packed, = (
        op for op in compiled_r3.physical_plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == "s0.l3.qkv_act_quant"
    )
    assert l3_abis["s0.l3.qkv_act_quant"] == "aclnnAscendQuantV3"
    assert packed.abi_binding.device_kernel_expansion == ("AscendQuantV2",)
    assert len(packed.output_ports) == 1 and packed.output_ports[0].dtype.value == "int8"
    assert l3_abis["s0.l3.q_b_act_quant"] == "aclnnAscendQuantV3"
    assert l3_abis["s0.l3.o_proj_act_quant"] == "aclnnAscendQuantV3"


def test_s2b_r4_draft_capture() -> None:
    # draft negative-layer nodes (norms, embeddings, select_hidden) stay captured in full mode.
    s_r4 = sim.resolve_scenario(
        sim.SimulationSpec(
            model="kimi-k3.1",
            hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=8),
            parallel=sim.ParallelSpec(dp=2, tp=4, ep=8, pp=1),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="bf16", graph_capture="full", flashcomm1=True),
            speculation=sim.SpeculationSpec(method="dspark", proposal_tokens=1),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16, max_num_batched_tokens=2048),
            expert=sim.ExpertOverrides(layers=2),
            admission_tier="structural_probe",
        ),
        enforce_production_admission=False,
    )
    compiled_r4 = compile_logical_step(sim.resolve_step(s_r4, sim.DecodeRequest(bs=4, ctx=256)), kv_pool_num_blocks=64)
    draft_modes = {
        k.occurrence_key[-1]: k.capture_mode
        for k in compiled_r4.physical_plan.kernels_by_rank[0][1]
        if k.occurrence_key[-1].startswith("draft0.")
    }
    assert draft_modes["draft0.main_norm"] == "aclgraph_full"
    assert draft_modes["draft0.query_embedding"] == "aclgraph_full"
    assert draft_modes["draft0.final_norm"] == "aclgraph_full"


def test_s2b_r5_embedding_move_capture() -> None:
    # nightly embedding_allreduce D2D TensorMove inherits pre-graph eager capture without op_id parsing.
    s_r5 = sim.resolve_scenario(
        sim.SimulationSpec(
            model="glm-5.3-flash",
            hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=8),
            parallel=sim.ParallelSpec(dp=1, tp=8, ep=8, pp=1),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w8a8", kv_cache_dtype="int8", graph_capture="full", flashcomm1=True),
            speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16, max_num_batched_tokens=2048),
            expert=sim.ExpertOverrides(layers=4),
            admission_tier="structural_probe",
        ),
        enforce_production_admission=False,
    )
    compiled_r5 = compile_logical_step(sim.resolve_step(s_r5, sim.DecodeRequest(bs=16, ctx=4096)))
    tm_modes = {
        k.occurrence_key[-1]: k.capture_mode
        for k in compiled_r5.physical_plan.kernels_by_rank[0][1]
        if k.abi_binding.abi_id == "TensorMove"
    }
    assert tm_modes["embedding_allreduce.nightly_tensor_move"] == "eager"
    # FlashComm1 shards draft output with ReduceScatter. All proposal
    # rounds must remain in the captured body and avoid an extra D2D copy.
    rank_ops = compiled_r5.physical_plan.kernels_by_rank[0][1]
    for step in range(3):
        prefix = f"draft{step}.s0.l0."
        reduction, = (k for k in rank_ops if k.occurrence_key[-1] == prefix + "output_reduce.reduce_scatter")
        assert (reduction.abi_binding.abi_id, reduction.capture_mode) == ("hcom_reduceScatter", "aclgraph_full")
        assert prefix + "attn_allreduce.nightly_tensor_move" not in tm_modes


def test_s2b_r6_scoped_qkv_input() -> None:
    # qkv_iproj_tp shards mla.qkv_a via role_from_category('mla.qkv_a') == attention_input.
    s_r6 = sim.resolve_scenario(
        sim.SimulationSpec(
            model="glm-5.3-flash",
            hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
            parallel=sim.ParallelSpec(dp=8, tp=1, ep=8, pp=1, scoped_tp=(("qkv_iproj_tp", 8),)),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="mxfp8", graph_capture="full"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16, max_num_batched_tokens=2048, role="pd_decode"),
            expert=sim.ExpertOverrides(layers=4),
            admission_tier="structural_probe",
        ),
        enforce_production_admission=False,
    )
    compiled_r6 = compile_logical_step(sim.resolve_step(s_r6, sim.DecodeRequest(bs=4, ctx=256)), kv_pool_num_blocks=64)
    l3_abis_r6 = {k.occurrence_key[-1]: k.abi_binding.abi_id for k in compiled_r6.physical_plan.kernels_by_rank[0][1]}
    assert l3_abis_r6["s0.l3.qkv_a:local_tp:gather"] == "hcom_allGather"
    assert l3_abis_r6["s0.l3.qkv_a"] == "hcom_alltoall"
