# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave II-B3 Step 3b SSA tests for ``iteration.py``, ``driver.py``, and ``mla_indexer_declaration.py``."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, OpFamilyId, PortName
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR, SpeculativeExecutionPolicy
from mindie_agent.sim.ir.logical_graph import (
    CANONICAL_ATTENTION_KINDS,
    LogicalModelGraph,
    LogicalOpNode,
)
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpRecurrentContract
from mindie_agent.sim.ir.op_extended_contracts import RewriteExecutionDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend import driver, iteration
from mindie_agent.sim.prediction.frontend.driver import (
    Frontend,
    LogicalIterationWork,
    LogicalModelProgram,
    SourceAttentionGraphBuilder,
)
from mindie_agent.sim.prediction.frontend.iteration import (
    bind_iteration_cache_pool_logical,
    bind_recover_ssm_commits_logical,
)
from mindie_agent.sim.prediction.operators.recurrent.leaf import COMMIT_INTENT_STAGE
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

pytestmark = pytest.mark.tier0

_FRONTEND_DIR = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "frontend"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"

_MIN_FRONTEND_PY_FILES = 20
_LOC_CEILINGS = {
    "iteration.py": 2694,
    "driver.py": 350,
}
_MIN_LOGICAL_CORES = 25
_FORBIDDEN_FILE_CALLS = frozenset({
    "gemm_op",
    "vector_op",
    "comm_op",
    "barrier_op",
    "cache_store_op",
})
_FORBIDDEN_CORE_KWARGS = frozenset({
    "recipe",
    "semantic_shape",
    "local_shape",
    "padded_shape",
    "launch_shape",
    "flops",
    "matrix_flops",
    "vector_ops",
    "mte2_bytes",
    "mte3_bytes",
    "hbm_bytes",
    "link_bytes",
    "precision_abi",
})

_LAYERS_HOMO = 4
_LAYERS_SMALL = 2
_TP_WIDTH = 2
_PREFILL_LEN = 32
_DECODE_CTX_1 = 64
_DECODE_CTX_2 = 65
_OUTPUT_TOKENS = 8
_STATE_HEADS = 16
_STATE_DK = 128
_STATE_DV = 128
_SPEC_PROPOSALS = 3
_SPEC_VERIFY_QLEN = 1 + _SPEC_PROPOSALS
_SPEC_ACCEPTED = 2
_COMMIT_LAYERS = 2
_PROMPT_LOOKUP_MIN = 3
_PROMPT_LOOKUP_MAX = 5


def test_whole_frontend_directory_zero_legacy_bridge() -> None:
    """Lock zero legacy ``emit_*_bridge`` references across every module in ``prediction/frontend/``."""
    py_files = sorted(_FRONTEND_DIR.rglob("*.py"))
    assert len(py_files) >= _MIN_FRONTEND_PY_FILES
    hits: list[str] = []
    for path in py_files:
        rel = path.relative_to(_FRONTEND_DIR).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
                hits.append(f"{rel}:L{node.lineno}:name:{node.id}")
            elif isinstance(node, ast.Attribute) and node.attr.startswith("emit_") and node.attr.endswith("_bridge"):
                hits.append(f"{rel}:L{node.lineno}:attr:{node.attr}")
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    names = (alias.name, alias.asname or "")
                    if any(n.startswith("emit_") and n.endswith("_bridge") for n in names):
                        hits.append(f"{rel}:L{node.lineno}:import:{alias.name}")
    assert hits == []


def test_iteration_and_driver_ast_purity_and_loc_ceilings() -> None:
    """Enforce zero legacy op builders, zero ``.recipe`` reads, pure ``*_logical`` cores, and LOC caps."""
    violations: list[str] = []
    logical_fn_count = 0
    for filename, ceiling in _LOC_CEILINGS.items():
        source = (_FRONTEND_DIR / filename).read_text(encoding="utf-8")
        lines = source.splitlines()
        if len(lines) > ceiling:
            violations.append(f"{filename}:LOC={len(lines)}>{ceiling}")
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
                violations.append(f"{filename}:L{node.lineno}:name:{node.id}")
            elif isinstance(node, ast.Attribute) and (
                node.attr == "recipe"
                or (node.attr.startswith("emit_") and node.attr.endswith("_bridge"))
            ):
                violations.append(f"{filename}:L{node.lineno}:attr:.{node.attr}")
            elif isinstance(node, ast.Call):
                callee = node.func
                name = (
                    callee.id
                    if isinstance(callee, ast.Name)
                    else (callee.attr if isinstance(callee, ast.Attribute) else "")
                )
                if name in _FORBIDDEN_FILE_CALLS:
                    violations.append(f"{filename}:L{node.lineno}:call:{name}")
            elif isinstance(node, ast.FunctionDef) and node.name.endswith("_logical"):
                logical_fn_count += 1
                for sub in ast.walk(node):
                    if isinstance(sub, ast.keyword) and sub.arg in _FORBIDDEN_CORE_KWARGS:
                        violations.append(f"{filename}:{node.name}:L{sub.lineno}:kw:{sub.arg}")
                    elif isinstance(sub, ast.Attribute) and sub.attr in {"recipe", "precision_abi"}:
                        violations.append(f"{filename}:{node.name}:L{sub.lineno}:attr:.{sub.attr}")
    assert logical_fn_count >= _MIN_LOGICAL_CORES
    assert violations == []


def test_iteration_driver_exports_and_ssa_entrypoints_preserved() -> None:
    """Keep all native SSA entrypoints for ``hub/spine.py`` and pure-SSA exports intact."""
    for sym in (
        "Frontend", "LogicalIterationWork", "LogicalModelProgram",
        "SourceAttentionGraphBuilder", "attention_policy_from_fields", "_build_dense_ffn",
    ):
        assert sym in vars(driver), f"missing driver.{sym}"
    for method in (
        "lower_iteration_logical", "program_logical", "body_logical", "assemble_attention_graph_logical",
        "logits_logical", "final_mixer_logical", "select_hidden_logical",
    ):
        assert method in dir(Frontend), f"missing Frontend.{method}"
    for sym in (
        "LogicalIterationWork", "LogicalModelProgram",
        "bind_iteration_cache_pool_logical", "bind_recover_ssm_commits_logical",
        "_append_service_tail_logical", "_annotate_geometry_logical", "_selection_json",
        "_LogicalLoweringRegion", "_Selections", "_without_service_fragments_logical",
        "_ProgramOptions", "_media_counts", "_resolve_semantic_context", "_configured_spec_k",
        "_FrontendIteration",
    ):
        assert sym in vars(iteration), f"missing iteration.{sym}"
    iter_tree = ast.parse((_FRONTEND_DIR / "iteration.py").read_text(encoding="utf-8"), filename="iteration.py")
    assert any(isinstance(n, ast.FunctionDef) and n.name == "_annotate_geometry_logical" for n in ast.walk(iter_tree))


def test_frontend_lower_iteration_program_body_and_cache_pool_logical_invariants() -> None:
    """Verify ``lower_iteration_logical``, ``program_logical``, ``body_logical``, and cache pool binding."""
    case = api.compose_case("qwen3-32b", _A3, options={
        "admission_mode": _PROBE, "layers": _LAYERS_HOMO, "tp": _TP_WIDTH, "dp": 1, "pp": 1,
        "quant": "bf16", "prompt_tokens": _PREFILL_LEN, "output_tokens": _OUTPUT_TOKENS,
        "concurrency": 1, "graph_capture_mode": "none",
    })
    prefill_plan = IterationPlan(requests=(RequestView("r0", _PREFILL_LEN, 0, True, "prefill"),), iteration=0)
    decode_plan1 = IterationPlan(requests=(RequestView("r0", 1, _DECODE_CTX_1, True, "decode"),), iteration=1)
    decode_plan2 = IterationPlan(requests=(RequestView("r0", 1, _DECODE_CTX_2, True, "decode"),), iteration=2)

    for assembly in ("service", "model"):
        fe_logical = Frontend()
        for plan in (prefill_plan, decode_plan1, decode_plan2):
            lwork = fe_logical.lower_iteration_logical(
                plan, case.model, case.runtime, case.machine, assembly=assembly, dispatch_fast_step=True,
            )
            assert isinstance(lwork, LogicalIterationWork)
            assert lwork.nodes
            assert all(isinstance(n, LogicalOpNode) for n in lwork.nodes)
            assert len({n.op_id for n in lwork.nodes}) == len(lwork.nodes)
            assert all(n.semantic_kind for n in lwork.nodes)
            assert any(n.data_deps for n in lwork.nodes)
            expected_tokens = _PREFILL_LEN if plan is prefill_plan else 1
            assert lwork.valid_tokens == expected_tokens
            assert lwork.padded_tokens >= expected_tokens
            assert lwork.mode == ("prefill" if plan is prefill_plan else "decode")
            assert lwork.replay_scope == "none"
            assert lwork.stage_count == 1

    fe_prog_l = Frontend()
    lprog = fe_prog_l.program_logical(
        prefill_plan, case.model, case.runtime, case.machine, assembly="service",
    )
    assert isinstance(lprog, LogicalModelProgram)
    assert lprog.work.nodes and all(isinstance(n, LogicalOpNode) for n in lprog.work.nodes)
    assert len({n.op_id for n in lprog.work.nodes}) == len(lprog.work.nodes)
    assert lprog.ports
    assert lprog.triggers
    assert lprog.layer_scope == "per_model_layer"
    assert isinstance(lprog.semantic_regions, tuple)
    assert lprog.assembly == "service"
    assert lprog.work.mode == "prefill"

    body_nodes, body_last = fe_prog_l.body_logical(
        case.model, case.runtime, prefill_plan.requests, ready="entry", mode="prefill", machine=case.machine,
    )
    assert body_nodes and body_last == body_nodes[-1].op_id
    assert all(isinstance(n, LogicalOpNode) for n in body_nodes)
    assert any("entry" in n.data_deps for n in body_nodes)

    mla_case = api.compose_case("deepseek-r1", _A3, options={
        "admission_mode": _PROBE, "layers": _LAYERS_SMALL, "tp": _TP_WIDTH, "dp": 1, "pp": 1,
        "quant": "w8a8", "prompt_tokens": _PREFILL_LEN, "output_tokens": _OUTPUT_TOKENS,
        "concurrency": 1, "graph_capture_mode": "none",
    })
    mla_spine = CanonicalOriginSpine(mla_case)
    mla_env = mla_spine.resolve_invocation(
        StepRequest(phase="decode", tokens=1, context=_DECODE_CTX_1, admission_mode=_PROBE),
    ).environment
    mla_work_l = Frontend().lower_iteration_logical(
        decode_plan1, mla_case.model, mla_case.runtime, mla_case.machine, assembly="service",
    )
    pooled_l = bind_iteration_cache_pool_logical(
        mla_work_l.nodes, mla_case.model, mla_env.cache_state_abis, arch="A3", flat_slab=False,
    )
    assert pooled_l and all(isinstance(n, LogicalOpNode) for n in pooled_l)
    assert len(pooled_l) >= len(mla_work_l.nodes)
    assert len({n.op_id for n in pooled_l}) == len(pooled_l)


def test_frontend_assemble_attention_graph_logical_on_real_ssa_graph() -> None:
    """Verify ``Frontend.assemble_attention_graph_logical`` expands real ``LogicalModelGraph`` identically."""
    case = api.compose_case("qwen3-32b", _A3, options={
        "admission_mode": _PROBE, "layers": _LAYERS_SMALL, "tp": _TP_WIDTH, "dp": 1, "pp": 1,
        "quant": "bf16", "prompt_tokens": _PREFILL_LEN, "output_tokens": _OUTPUT_TOKENS, "concurrency": 1,
    })
    spine = CanonicalOriginSpine(case)
    raw_graph = spine.resolve_invocation(
        StepRequest(phase="decode", tokens=1, context=_DECODE_CTX_1, admission_mode=_PROBE),
    ).logical_graph
    assert isinstance(raw_graph, LogicalModelGraph)
    assembled = Frontend.assemble_attention_graph_logical(raw_graph)
    expected = SourceAttentionGraphBuilder().assemble(raw_graph)
    assert isinstance(assembled, LogicalModelGraph)
    assert assembled == expected
    attn_nodes = [
        n for _, nodes in assembled.nodes_by_rank for n in nodes
        if n.semantic_kind in CANONICAL_ATTENTION_KINDS
    ]
    assert attn_nodes
    assert all(isinstance(n, LogicalOpNode) for n in attn_nodes)


def _pending_commit_intent_logical(
    *, op_id: str, dep: str, layer: int, family_kind: Literal["kda", "gdn"], requests: tuple[str, ...],
) -> LogicalOpNode:
    builder = LogicalGraphBuilder(role="decode", stage=0, layer_idx=layer, requests=requests)
    shape = (len(requests), _STATE_HEADS, _STATE_DK, _STATE_DV)
    builder.native_vector(
        ((PortName("state"), builder.input("state", shape, DTypeCode.BF16)),),
        family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(DTypeCode.BF16),
        extra_deps=(NodeId(dep),),
        name=op_id,
    )
    (raw,) = builder.emit_logical_nodes()
    return replace(
        raw,
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("state"), data_version=Slot.of(f"layer{layer}:v0")),),
        ),
        execution=OpExecutionContract(
            recurrent=OpRecurrentContract(
                state_contract=Slot.of(COMMIT_INTENT_STAGE),
                recurrent_attention_kind=Slot.of(family_kind),
                dk=Slot.of(_STATE_DK),
                dv=Slot.of(_STATE_DV),
            ),
            rewrite=Slot.of(RewriteExecutionDeclaration(owner_id=Slot.of(NodeId(f"layer{layer}")))),
        ),
    )


@pytest.mark.parametrize(("family_kind", "shared_kda", "expect_kda_plan", "expected_publishes"), [
    ("kda", True, True, _COMMIT_LAYERS),
    ("kda", False, False, 0),
    ("gdn", True, False, _COMMIT_LAYERS),
])
def test_recover_ssm_commits_logical_invariants(
    family_kind: Literal["kda", "gdn"], shared_kda: bool, expect_kda_plan: bool, expected_publishes: int,
) -> None:
    """Verify native SSA ``bind_recover_ssm_commits_logical`` contracts for shared KDA, single KDA, and GDN."""
    requests = ("req0", "req1")
    views = (
        RequestView(
            "req0", _SPEC_VERIFY_QLEN, _DECODE_CTX_1, True, "decode",
            draft_proposal_tokens=_SPEC_PROPOSALS, draft_advanced_tokens=_SPEC_ACCEPTED,
        ),
        RequestView(
            "req1", _SPEC_VERIFY_QLEN, _DECODE_CTX_1, True, "decode",
            draft_proposal_tokens=_SPEC_PROPOSALS, draft_advanced_tokens=1,
        ),
    )
    intents_logical = tuple(
        _pending_commit_intent_logical(
            op_id=f"s0.l{layer}.recover_ssm_commit",
            dep=f"s0.l{layer}.recurrent_scan",
            layer=layer,
            family_kind=family_kind,
            requests=requests,
        )
        for layer in range(_COMMIT_LAYERS)
    )
    case = api.compose_case("qwen3-32b", _A3, options={
        "admission_mode": _PROBE, "layers": _LAYERS_SMALL, "tp": _TP_WIDTH, "dp": 1, "pp": 1,
        "quant": "bf16", "prompt_tokens": _PREFILL_LEN, "output_tokens": _OUTPUT_TOKENS, "concurrency": 1,
    })
    events = {"req0": "s0.rejection_sample", "req1": "s0.rejection_sample"}
    bound_l = bind_recover_ssm_commits_logical(
        intents_logical, views=views, acceptance_events=events,
        state_bindings=None, runtime=case.runtime, machine=case.machine, shared_kda_launch=shared_kda,
    )
    assert bound_l
    assert all(isinstance(n, LogicalOpNode) for n in bound_l)
    assert len({n.op_id for n in bound_l}) == len(bound_l)
    assert all(n.data_deps for n in bound_l)
    assert all(not n.ports.input_shape.present and not n.ports.output_shape.present for n in bound_l)
    assert any(n.op_id.endswith("kda_prepare_commit_plan") for n in bound_l) is expect_kda_plan
    assert any(n.op_id.endswith("kda_compact_conv_state") for n in bound_l) is expect_kda_plan
    publishes = [n for n in bound_l if n.execution.recurrent.state_contract == Slot.of("state_publish")]
    assert len(publishes) == expected_publishes
    assert any("s0.rejection_sample" in n.data_deps for n in bound_l)


def test_ngram_propose_logical_e2e_on_real_model() -> None:
    """Verify non-neural ngram propose lowering in ``lower_iteration_logical`` emits pure SSA nodes."""
    case = api.compose_case("qwen3-32b", _A5, options={
        "admission_mode": _PROBE, "layers": _LAYERS_SMALL, "tp": _TP_WIDTH, "dp": 1, "pp": 1,
        "quant": "bf16", "prompt_tokens": _PREFILL_LEN, "output_tokens": _OUTPUT_TOKENS,
        "concurrency": 1, "graph_capture_mode": "none",
    })
    ngram_rt = replace(
        case.runtime,
        engine_feature_essence=Slot.of(
            EngineFeatureEssenceIR(
                speculative=SpeculativeExecutionPolicy(
                    method="ngram",
                    draft_mode="ngram",
                    num_speculative_tokens=_SPEC_PROPOSALS,
                    acceptance_mode="uniform_geometric",
                    prompt_lookup_min_max=(_PROMPT_LOOKUP_MIN, _PROMPT_LOOKUP_MAX),
                ),
            )
        ),
    )
    plan = IterationPlan(
        requests=(
            RequestView(
                "r0", _SPEC_VERIFY_QLEN, _DECODE_CTX_1, True, "decode",
                draft_proposal_tokens=_SPEC_PROPOSALS, draft_advanced_tokens=_SPEC_ACCEPTED,
            ),
        ),
        iteration=1,
    )
    lwork = Frontend().lower_iteration_logical(plan, case.model, ngram_rt, case.machine, assembly="service")
    assert isinstance(lwork, LogicalIterationWork)
    assert lwork.mode == "decode"
    assert all(isinstance(n, LogicalOpNode) for n in lwork.nodes)
    by_id = {n.op_id: n for n in lwork.nodes}
    assert "ngram_gpu_scan" in by_id
    assert "ngram_gpu_propose" in by_id
    assert "ngram_gpu_scan" in by_id["ngram_gpu_propose"].data_deps
