# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Architecture governance gate (AG001..AG011) verification.

[Role] Verify ``scripts/check_arch_governance.py`` catches flat ISA/CANN module
  sprawl, direct/dynamic/re-exported leaf access, ``service_modes`` and
  ``compute_peaks`` capability sniffing, missing ISA leaf provenance, silent
  physical hardware defaults, upward layer DAG imports, artificial shard sprawl,
  and unreachable operator modules while exempting model catalog JSON configs,
  legal ``service_rate`` lookups, and ``None`` optional overrides.
[Invariants] Real repository has zero non-allowlisted violations and zero
  violations under ``mindie_agent/sim/prediction/operators/<family>/**``. Multiset
  differential subtraction never waives governed operator packages.
[Timeouts & Locks] Local Tier-0 AST scans and bounded physical probes.
[Side-Effect Policy] Writes synthetic fixtures only inside pytest ``tmp_path``.
"""
from __future__ import annotations

from dataclasses import replace
from functools import wraps
from pathlib import Path, PurePosixPath

import pytest
import scripts.ci.sim.check_arch_governance as arch_gov
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT
from mindie_agent.sim.prediction.frontend.gdn_call_builders import make_call
from mindie_agent.sim.prediction.frontend.recurrent_linear_geometry import (
    CONV,
    GATING,
    GDN_RECURRENT_RECIPE,
)
from mindie_agent.sim.prediction.frontend.sparse_builders import BF16_V2_RECIPE
from mindie_agent.sim.prediction.operators.linear_attention.leaf import LINEAR_ATTENTION_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sparse_indexer import leaf as indexer_leaf
from mindie_agent.sim.schema.common import ModelingError
from scripts.ci.sim import _arch_governance_runtime as runtime_checks
from scripts.ci.sim import check_template_provenance

pytestmark = pytest.mark.tier0

REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_SRC_ROOT = runtime_checks.resolve_sim_src_root(REPO_ROOT)
INDEXER_HEADS = 4
INDEXER_HEAD_DIM = 128
INDEXER_COMPRESSION = 4


@pytest.mark.case_timeout(45)
def test_real_repository_passes_arch_governance_gate():
    real_all = arch_gov.scan_repository(REPO_ROOT)
    assert arch_gov.filter_allowlisted(real_all) == ()
    assert not any(
        len(v.path.parts) == 6 and v.path.parts[:4] == ("mindie_agent", "sim", "prediction", "operators")
        for v in real_all
    )


def test_arch_governance_rules_ag001_through_ag005_and_differential_mode(tmp_path):
    (tmp_path / "configs" / "models").mkdir(parents=True)
    (tmp_path / "configs" / "models" / "qwen3.5-35b-a3b.json").write_text("{}", encoding="utf-8")

    pkg = tmp_path / "mindie_agent" / "sim" / "prediction"
    fam = pkg / "operators" / "demo"
    fam.mkdir(parents=True)
    (pkg / "bad_arch22.py").write_text("X = 1\n", encoding="utf-8")
    (fam / "__init__.py").write_text(
        "from . import arch22\n__all__ = ['arch22']\n", encoding="utf-8"
    )
    (fam / "arch22.py").write_text('"""Missing abi and sources."""\nVAL = 1\n', encoding="utf-8")
    (pkg / "bad_caller.py").write_text(
        "import importlib\n"
        "from mindie_agent.sim.prediction.operators.demo import arch22\n"
        "from mindie_agent.sim.prediction.operators import demo as d\n"
        "def f(ctx):\n"
        "    _ = d.arch22\n"
        "    _ = getattr(d, 'arch35')\n"
        "    importlib.import_module('mindie_agent.sim.prediction.operators.demo.arch22')\n"
        "    if 'mte2_aic_dram' in ctx.service_modes:\n"
        "        return 1\n"
        "    if ctx.service_modes.get('mte2_aiv_dram'):\n"
        "        return 2\n"
        "    if 'fp8' in ctx.compute_peaks:\n"
        "        return 3\n"
        "    if ctx.peak('bf16') > 100.0:\n"
        "        return 4\n"
        "    return 0\n",
        encoding="utf-8",
    )
    (pkg / "good_caller.py").write_text(
        "def ok(ctx):\n"
        "    return ctx.service_rate('mte2_aiv_dram')\n",
        encoding="utf-8",
    )

    found = arch_gov.scan_repository(tmp_path)
    rules_by_file: dict[str, set[str]] = {}
    for item in found:
        rules_by_file.setdefault(item.path.as_posix(), set()).add(item.rule)

    assert "configs/models/qwen3.5-35b-a3b.json" not in rules_by_file
    assert "mindie_agent/sim/prediction/good_caller.py" not in rules_by_file
    assert "AG001" in rules_by_file["mindie_agent/sim/prediction/bad_arch22.py"]
    assert "AG002" in rules_by_file["mindie_agent/sim/prediction/operators/demo/__init__.py"]
    assert "AG005" in rules_by_file["mindie_agent/sim/prediction/operators/demo/arch22.py"]
    assert {"AG002", "AG003", "AG004"} <= rules_by_file["mindie_agent/sim/prediction/bad_caller.py"]

    delta = arch_gov.new_violations(found, found)
    assert len(delta) > 0
    assert all(
        v.path.as_posix().startswith("mindie_agent/sim/prediction/operators/demo/")
        for v in delta
    )


def test_arch_governance_tightened_loopholes(tmp_path):
    pkg = tmp_path / "mindie_agent" / "sim" / "prediction"
    fam = pkg / "operators" / "demo"
    fam.mkdir(parents=True)
    # Owning family __init__.py static absolute import is allowed; aliased __all__ re-export is rejected.
    (fam / "__init__.py").write_text(
        "import mindie_agent.sim.prediction.operators.demo.arch22 as engine\n"
        "__all__ = ['engine']\n",
        encoding="utf-8",
    )
    # AG005 loopholes: comment (not docstring) Upstream-ABI, bare AnnAssign STRATEGY, 7-char SHA.
    (fam / "arch22.py").write_text(
        "# Upstream-ABI: fake_comment_abi\n"
        "from mindie_agent.sim.schema.datapath import SourceRef\n"
        "STRATEGY: object\n"
        "SOURCES = (\n"
        "    SourceRef('cann/ops-transformer', '2d3f4f6', 'a/b.cpp', '0' * 64),\n"
        ")\n",
        encoding="utf-8",
    )
    # Keyword family directory must be rejected as an unmanaged ISA leaf (AG001).
    kw_fam = pkg / "operators" / "class"
    kw_fam.mkdir(parents=True)
    (kw_fam / "arch22.py").write_text("X = 1\n", encoding="utf-8")

    # AG003/AG004 subscript & compute_peaks map truthiness sniffing.
    (pkg / "subscript_sniff.py").write_text(
        "def g(ctx):\n"
        "    if 'mte2_aiv_dram' in ctx['service_modes']:\n"
        "        return 1\n"
        "    if ctx.compute_peaks:\n"
        "        return 2\n"
        "    if 'fp8' in ctx['compute_peaks']:\n"
        "        return 3\n"
        "    return 0\n",
        encoding="utf-8",
    )

    found = arch_gov.scan_repository(tmp_path)
    by_file: dict[str, list[arch_gov.Violation]] = {}
    for item in found:
        by_file.setdefault(item.path.as_posix(), []).append(item)

    init_msgs = [v.message for v in by_file.get("mindie_agent/sim/prediction/operators/demo/__init__.py", ())]
    assert any("must not re-export leaf 'engine'" in m for m in init_msgs)
    assert not any("forbidden leaf access" in m for m in init_msgs)

    leaf_msgs = [v.message for v in by_file.get("mindie_agent/sim/prediction/operators/demo/arch22.py", ())]
    assert any("module docstring" in m for m in leaf_msgs)
    assert any("STRATEGY" in m for m in leaf_msgs)
    assert any("malformed SourceRef" in m or "SourceRef must statically" in m for m in leaf_msgs)

    kw_rules = {v.rule for v in by_file.get("mindie_agent/sim/prediction/operators/class/arch22.py", ())}
    assert "AG001" in kw_rules

    sniff_rules = {v.rule for v in by_file.get("mindie_agent/sim/prediction/subscript_sniff.py", ())}
    assert {"AG003", "AG004"} <= sniff_rules

    # Valid leaf scanned with --refs-root pointing at a directory lacking the repo must emit AG005.
    valid_sha = "a" * 64
    valid_rev = "b" * 40
    (fam / "arch22.py").write_text(
        '"""Valid leaf.\n\nUpstream-ABI: aclnnDemo\n"""\n'
        "from mindie_agent.sim.schema.datapath import SourceRef\n"
        "STRATEGY = object()\n"
        f"SOURCES = (SourceRef('cann/missing-repo', '{valid_rev}', 'src/a.cpp', '{valid_sha}'),)\n",
        encoding="utf-8",
    )
    missing_refs = tmp_path / "empty_refs"
    missing_refs.mkdir()
    refs_found = arch_gov.scan_repository(tmp_path, refs_root=missing_refs)
    assert any(
        v.rule == "AG005" and "refs repo directory not found" in v.message
        for v in refs_found
    )


def test_arch_governance_repo_map_overrides_refs_root_and_validates_sha(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    repo_dir = tmp_path / "custom-sibling"
    repo_dir.mkdir(parents=True)
    payload = b"def kernel():\n    return 42\n"
    rev = "c" * 40
    sha = hashlib.sha256(payload).hexdigest()
    seen_dirs: list[str] = []

    def fake_run(cmd, **_kwargs):
        seen_dirs.append(cmd[2])
        if cmd[2] != str(repo_dir.resolve()):
            return SimpleNamespace(returncode=1, stdout="", stderr="missing")
        if cmd[3:5] == ["cat-file", "-t"]:
            target = cmd[5]
            if target == rev:
                return SimpleNamespace(returncode=0, stdout="commit\n", stderr="")
            if target == "e" * 40:
                return SimpleNamespace(returncode=0, stdout="tree\n", stderr="")
            if target == f"{rev}:pkg/kernel.py":
                return SimpleNamespace(returncode=0, stdout="blob\n", stderr="")
            if target == f"{rev}:pkg":
                return SimpleNamespace(returncode=0, stdout="tree\n", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="missing")
        if cmd[3:5] == ["cat-file", "blob"] and cmd[5] == f"{rev}:pkg/kernel.py":
            return SimpleNamespace(returncode=0, stdout=payload, stderr=b"")
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"missing")

    monkeypatch.setattr(arch_gov.subprocess, "run", fake_run)

    proj = tmp_path / "proj"
    fam = proj / "mindie_agent" / "sim" / "prediction" / "operators" / "demo"
    fam.mkdir(parents=True)
    (fam / "arch35.py").write_text(
        '"""Demo leaf.\n\nUpstream-ABI: aclnnDemo\n"""\n'
        "from mindie_agent.sim.schema.datapath import SourceRef\n"
        "STRATEGY = object()\n"
        f"SOURCES = (SourceRef('org/custom-sibling', '{rev}', 'pkg/kernel.py', '{sha}'),)\n",
        encoding="utf-8",
    )
    empty_refs = tmp_path / "empty_refs"
    empty_refs.mkdir()

    assert arch_gov.scan_repository(
        proj, refs_root=empty_refs, repo_map={"custom-sibling": repo_dir}
    ) == ()
    assert str(repo_dir.resolve()) in seen_dirs
    assert arch_gov.main([
        "--root", str(proj),
        "--refs-root", str(empty_refs),
        "--repo-map", f"org/custom-sibling={repo_dir}",
    ]) == arch_gov.EXIT_OK
    assert arch_gov.main(["--root", str(proj), "--repo-map", "broken_entry"]) == arch_gov.EXIT_USAGE

    bad_sha = "d" * 64
    (fam / "arch35.py").write_text(
        '"""Demo leaf.\n\nUpstream-ABI: aclnnDemo\n"""\n'
        "from mindie_agent.sim.schema.datapath import SourceRef\n"
        "STRATEGY = object()\n"
        f"SOURCES = (SourceRef('org/custom-sibling', '{rev}', 'pkg/kernel.py', '{bad_sha}'),)\n",
        encoding="utf-8",
    )
    mismatch = arch_gov.scan_repository(
        proj, refs_root=empty_refs, repo_map={"custom-sibling": repo_dir}
    )
    assert any(v.rule == "AG005" and "SHA-256 mismatch" in v.message for v in mismatch)

    tree_rev = "e" * 40
    (fam / "arch35.py").write_text(
        '"""Demo leaf.\n\nUpstream-ABI: aclnnDemo\n"""\n'
        "from mindie_agent.sim.schema.datapath import SourceRef\n"
        "STRATEGY = object()\n"
        f"SOURCES = (SourceRef('org/custom-sibling', '{tree_rev}', 'pkg/kernel.py', '{sha}'),"
        f" SourceRef('org/custom-sibling', '{rev}', 'pkg', '{sha}'))\n",
        encoding="utf-8",
    )
    bad_types = arch_gov.scan_repository(
        proj, refs_root=empty_refs, repo_map={"custom-sibling": repo_dir}
    )
    assert any(v.rule == "AG005" and "not a git commit" in v.message for v in bad_types)
    assert any(v.rule == "AG005" and "not a git blob" in v.message for v in bad_types)


def test_governance_checks_live_recipe_and_implementation_ownership():
    assert runtime_checks.verify_ag006_ownership() == ()


def test_template_provenance_resolves_declared_cann_symbols_statically(tmp_path):
    symbols = tmp_path / "mindie_agent/contracts/abi_registry/symbols.py"
    symbols.parent.mkdir(parents=True)
    symbols.write_text('MlaProlog: Final = "aclnnMlaProlog"\nraise RuntimeError("do not import")\n', encoding="utf-8")
    catalog = tmp_path / "mindie_agent/sim/templates/catalog.py"
    catalog.parent.mkdir(parents=True)
    catalog.write_text(
        "from mindie_agent.contracts.abi_registry import symbols as cann_symbols\n"
        "TemplateSourceRef('repo', 'revision', 'file', 'digest', cann_symbols.MlaProlog, (1, 1))\n"
        "TemplateSourceRef('repo', 'revision', 'file', 'digest', cann_symbols.Unknown, (1, 1))\n",
        encoding="utf-8",
    )
    refs, violations = check_template_provenance._ast_references(tmp_path)
    assert [ref["symbol"] for _, ref in refs] == ["aclnnMlaProlog"]
    assert violations == [
        check_template_provenance.Violation(
            "mindie_agent/sim/templates/catalog.py:3", "invalid_static_source_ref:unknown_cann_symbol:Unknown",
        ),
    ]


def test_governance_checks_registered_implementation_ids_and_kernel_family():
    registry = DefaultLeafFamilyRegistry()
    indexer = registry.descriptor_for_family("sparse_indexer").value
    wrong_owner = registry.descriptor_for_family("linear_attention").value.kernel
    bad_id = " bad_implementation_id "
    invalid = replace(indexer, kernel=wrong_owner, owned_implementation_ids=frozenset({bad_id}))
    findings = runtime_checks._check_leaf_ownership(DefaultLeafFamilyRegistry((invalid,)))
    assert {item.fingerprint for item in findings} == {
        "AG006:family:sparse_indexer:builder",
        f"AG006:implementation:{bad_id}",
    }


def test_composed_decode_dispatches_recurrence_inside_linear_attention():
    registry = DefaultLeafFamilyRegistry()
    spine, environment, kernels, external = runtime_checks._gdn_decode_probe(registry)
    assert external == ()
    op, = (op for recipe, op in kernels if recipe == GDN_RECURRENT_RECIPE)
    program, modules = runtime_checks._observe_leaf_program(spine, op, environment.hardware)
    assert op.validate_executable_abi().abi_available is True
    assert program.family == "linear_attention"
    assert program.implementation_id == "ascend_gdn_decode"
    assert len(modules) >= 2
    assert all(module == "mindie_agent.sim.prediction.operators.linear_attention.leaf" for module in modules)


def test_governance_rejects_external_gdn_dispatch_callback():
    class ExternalGdnKernel:
        def build_program(self, op, hw):
            return LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(op, hw)

    descriptor = replace(LINEAR_ATTENTION_DESCRIPTOR, kernel=ExternalGdnKernel())
    findings = runtime_checks._check_leaf_ownership(DefaultLeafFamilyRegistry((descriptor,)))
    assert any(
        item.rule == "AG006" and item.fingerprint == "AG006:family:linear_attention:builder"
        and __name__ in item.message
        for item in findings
    )


def test_governance_rejects_unowned_gdn_recipe():
    registry = DefaultLeafFamilyRegistry()
    _, _, kernels, _ = runtime_checks._gdn_decode_probe(registry)
    op, = (op for recipe, op in kernels if recipe == GDN_RECURRENT_RECIPE)
    descriptor = replace(LINEAR_ATTENTION_DESCRIPTOR, owned_implementation_ids=frozenset({"gdn_prefill_arch35"}))
    incomplete = DefaultLeafFamilyRegistry((descriptor,))
    assert op.abi_binding.implementation_id not in incomplete.owned_implementation_ids
    with pytest.raises(ValueError, match="ascend_gdn_decode"):
        incomplete.lookup(op)


def test_governance_rejects_external_implementation_recipe_builder(monkeypatch):
    original = indexer_leaf.SparseIndexerLeaf.build_program

    @wraps(original)
    def external_builder(self, op, hw):
        return original(self, op, hw)

    monkeypatch.setattr(indexer_leaf.SparseIndexerLeaf, "build_program", external_builder)
    registry = DefaultLeafFamilyRegistry((indexer_leaf.SPARSE_INDEXER_LEAF,))
    findings = runtime_checks._check_leaf_ownership(registry)
    assert any(
        item.rule == "AG006" and item.fingerprint == "AG006:family:sparse_indexer:builder"
        and __name__ in item.message
        for item in findings
    )


def test_governance_observes_indexer_builder_used_by_dispatch(monkeypatch):
    original = indexer_leaf._program

    @wraps(original)
    def external_builder(*args, **kwargs):
        return original(*args, **kwargs)

    monkeypatch.setattr(indexer_leaf, "_program", external_builder)
    registry = DefaultLeafFamilyRegistry()
    findings = runtime_checks._verify_live_dispatch(registry)
    assert any(
        item.rule == "AG006" and item.fingerprint == f"AG006:dispatch:{BF16_V2_RECIPE}"
        and __name__ in item.message
        for item in findings
    )


def test_strict_gate_checks_runtime_with_and_without_differential_base(monkeypatch):
    monkeypatch.setattr(arch_gov, "scan_repository", lambda *args, **kwargs: ())
    # The synthetic runtime violation must be the sole cause of a strict failure.
    monkeypatch.setattr(arch_gov, "check_ag012", lambda root: ())
    monkeypatch.setattr(arch_gov, "audit_ag021", lambda root: ())
    monkeypatch.setattr(arch_gov, "scan_runtime", lambda root: (
        arch_gov.Violation("AG006", PurePosixPath("recipes.py"), 1, "AG006:recipe:test", "invalid owner"),
    ))
    assert arch_gov.main([]) == arch_gov.EXIT_OK
    assert arch_gov.main(["--strict"]) == arch_gov.EXIT_VIOLATIONS
    assert arch_gov.main(["--strict", "--base", "HEAD"]) == arch_gov.EXIT_VIOLATIONS


def test_governance_rejects_heuristic_identifiers_in_nested_operator_modules(tmp_path):
    operators = tmp_path / "mindie_agent" / "sim" / "prediction" / "operators"
    family = operators / "demo"
    nested = family / "planner"
    nested.mkdir(parents=True)
    (operators / "shared.py").write_text("overlap_decay = 1\n", encoding="utf-8")
    (family / "valid.py").write_text(
        "# overlap_decay is prohibited\n"
        "def plan(state_decay):\n"
        "    return state_decay\n",
        encoding="utf-8",
    )
    invalid = nested / "invalid.py"
    invalid.write_text(
        "CACHED_REFILL_DISCOUNT = 1\n"
        "def plan(ctx, overlap_decay):\n"
        "    return ctx.key64_turnaround_fudge * ctx.heuristicFactor\n",
        encoding="utf-8",
    )
    findings = arch_gov.scan_repository(tmp_path)
    assert {item.message.split("'")[1] for item in findings} == {
        "CACHED_REFILL_DISCOUNT", "overlap_decay", "key64_turnaround_fudge", "heuristicFactor",
    }
    assert all(item.rule == "AG007" and item.path == invalid.relative_to(tmp_path) for item in findings)
    assert arch_gov.new_violations(findings, findings) == findings


def test_discrimination_checks_fixed_context_and_real_cache_byte_ledgers(monkeypatch):
    assert arch_gov.verify_ag007_discrimination() == ()
    assert arch_gov.verify_ag007_discrimination(context_tokens=1022, multi_query_tokens=3) == ()

    cold, warm = runtime_checks._cache_ledgers(None)
    assert cold.logical_tensor_bytes == warm.logical_tensor_bytes < warm.aligned_transfer_bytes
    assert cold.aligned_transfer_bytes == warm.aligned_transfer_bytes
    assert cold.dram_bus_transaction_bytes > warm.dram_bus_transaction_bytes

    context = 1024
    query_sizes = []

    def constant_work(query_tokens, context_tokens):
        assert context_tokens == context
        query_sizes.append(query_tokens)
        return context_tokens

    monkeypatch.setattr(runtime_checks, "_cache_ledgers", lambda pattern: (cold, cold))
    assert arch_gov.verify_ag007_discrimination(constant_work, context_tokens=context) == (
        "cold and warm L2 reads must use less DRAM when warm",
        "same-context multi-query plan must increase physical work",
    )
    assert query_sizes == [1, 2]
    monkeypatch.setattr(runtime_checks, "_cache_ledgers", lambda pattern: (
        cold, replace(warm, logical_tensor_bytes=0),
    ))
    assert arch_gov.verify_ag007_discrimination() == (
        "cold and warm L2 reads changed logical or aligned bytes",
    )


@pytest.mark.case_timeout(45)
def test_discrimination_rejects_uniform_indexer_qk_flop_discount(monkeypatch):
    original = indexer_leaf._score

    def discounted_work(*args):
        stages, memory, useful_flops = original(*args)
        return stages, memory, tuple((dtype, 0.5 * flops) for dtype, flops in useful_flops)

    monkeypatch.setattr(indexer_leaf, "_score", discounted_work)
    expected = (
        "BF16 indexer QK FLOPs for q=1, context=1024 must be 262144, got 131072",
        "BF16 indexer QK FLOPs for q=2, context=1024 must be 524288, got 262144",
    )
    assert arch_gov.verify_ag007_discrimination() == expected
    findings = runtime_checks.scan_runtime(REPO_ROOT)
    assert tuple(item.fingerprint for item in findings if item.rule == "AG007") == tuple(
        f"AG007:{message}" for message in expected
    )


def test_lightning_defaults_execute_through_the_sparse_indexer_owner():
    query_tokens, context_tokens = 2, 1024
    registry = DefaultLeafFamilyRegistry()
    assert runtime_checks._verify_live_dispatch(registry) == []
    pairs = sum((context_tokens + row + 1) // INDEXER_COMPRESSION for row in range(query_tokens))
    assert runtime_checks._indexer_query_probe()(query_tokens, context_tokens) == (
        2 * pairs * INDEXER_HEADS * INDEXER_HEAD_DIM
    )


@pytest.mark.parametrize(("recipe_id", "family", "implementation"), (
    (CONV, "causal_conv", CONV),
    (GDN_RECURRENT_RECIPE, "linear_attention", "ascend_gdn_decode"),
))
def test_decode_kernel_requires_executable_abi_and_uses_registered_leaf(recipe_id, family, implementation):
    registry = DefaultLeafFamilyRegistry()
    spine, environment, kernels, external = runtime_checks._gdn_decode_probe(registry)
    assert GATING not in external
    op, = (op for recipe, op in kernels if recipe == recipe_id)
    abi = op.validate_executable_abi()
    assert abi.abi_available is True
    assert abi.implementation_id == implementation
    unbound = replace(op, abi_binding=replace(abi, abi_available=False))
    with pytest.raises(ValueError, match=f"^executable_abi_unavailable:{implementation}$"):
        spine.lower_kernel(unbound, environment.hardware)

    program = spine.lower_kernel(op, environment.hardware).source
    assert program.family == family
    assert program.implementation_id == implementation
    assert program.lineage.aclnn_symbol == abi.aclnn_symbol
    assert program.total_work.hbm_read_bytes + program.total_work.hbm_write_bytes > 0


def test_ag006_and_ag008_block_flat_builders_parallel_concepts_shards_and_bypass_kwargs(tmp_path):
    proj = tmp_path / "repo"
    pred = proj / "mindie_agent" / "sim" / "prediction"
    ops = pred / "operators" / "demo"
    ops.mkdir(parents=True)
    (pred / "__init__.py").write_text("", encoding="utf-8")
    (pred / "shadow_op.py").write_text(
        "class RaggedSequenceBatch:\n    pass\n"
        "def build(op, geom, ragged_batch=None):\n"
        "    return OperatorPlan(op, geom)\n",
        encoding="utf-8",
    )
    (pred / "demo_helpers.py").write_text("class RequestView:\n    pass\n", encoding="utf-8")
    (ops / "__init__.py").write_text("", encoding="utf-8")
    (ops / "core.py").write_text("def plan(op, *, memory_view=None):\n    return op\n", encoding="utf-8")

    findings = arch_gov.scan_repository(proj)
    by_rule = {(item.rule, item.fingerprint) for item in findings}
    assert any(rule == "AG006" and "flat_builder" in fp for rule, fp in by_rule)
    assert any(rule == "AG006" and "flat_plan_call" in fp for rule, fp in by_rule)
    assert any(rule == "AG008" and "parallel_concept" in fp for rule, fp in by_rule)
    assert any(rule == "AG008" and "duplicate_concept" in fp for rule, fp in by_rule)
    assert any(rule == "AG008" and "shard_file" in fp for rule, fp in by_rule)
    assert any(rule == "AG008" and "bypass_arg" in fp for rule, fp in by_rule)
    assert any(rule == "AG008" and "op_bypass_arg" in fp for rule, fp in by_rule)


def test_ag008_flat_prediction_ratchet_and_operator_package_fanout(tmp_path):
    proj = tmp_path / "repo"
    pred = proj / "mindie_agent" / "sim" / "prediction"
    ops = pred / "operators" / "bloated"
    ops.mkdir(parents=True)
    for idx in range(arch_gov.MAX_FLAT_PREDICTION_MODULES + 1):
        (pred / f"mod_{idx}.py").write_text("", encoding="utf-8")
    for idx in range(arch_gov.MAX_OPERATOR_PACKAGE_FILES + 1):
        (ops / f"op_{idx}.py").write_text("", encoding="utf-8")
    findings = arch_gov.scan_repository(proj)
    fps = {item.fingerprint for item in findings if item.rule == "AG008"}
    assert "AG008:flat_prediction_ratchet" in fps
    assert "AG008:package_fanout:bloated" in fps


def test_ag009_blocks_silent_physical_defaults_and_allows_none_overrides_and_custom_hw(tmp_path):
    proj = tmp_path / "repo"
    pred = proj / "mindie_agent" / "sim" / "prediction"
    pred.mkdir(parents=True)
    (pred / "bad_defaults.py").write_text(
        "DEFAULT_AIC_CORES = 32\n"
        "_DEFAULT_VECTOR_CLOCK_HZ = 1e9\n"
        "def default_hierarchy():\n    return None\n"
        "def f(cores: int = 32, *, clock_hz: float = 1e9):\n"
        "    h = default_hierarchy()\n"
        "    eff = cores or 32\n"
        "    return (h, eff, clock_hz)\n",
        encoding="utf-8",
    )
    (pred / "clean_overrides.py").write_text(
        "def g(cores: int | None = None, *, clock_hz: float | None = None, aiv: bool = False):\n"
        "    return (cores or 0, clock_hz or 0.0, aiv)\n",
        encoding="utf-8",
    )
    (proj / "mindie_agent" / "sim" / "custom_hardware_custom.py").write_text(
        "DEFAULT_AIC_CORES = 32\ndef derive(aic_count: int = 36):\n    return aic_count\n",
        encoding="utf-8",
    )
    (proj / "mindie_agent" / "sim" / "hardware_derivation.py").write_text(
        "def derive(clock_hz: float = 1.65e9):\n    return clock_hz\n",
        encoding="utf-8",
    )
    findings = [v for v in arch_gov.scan_repository(proj) if v.rule == "AG009"]
    files = {v.path.as_posix() for v in findings}
    fps = {v.fingerprint for v in findings}
    assert files == {"mindie_agent/sim/prediction/bad_defaults.py"}
    assert any("fallback_const" in fp and "DEFAULT_AIC_CORES" in fp for fp in fps)
    assert any("fallback_const" in fp and "_DEFAULT_VECTOR_CLOCK_HZ" in fp for fp in fps)
    assert any("fallback_fn" in fp and "default_hierarchy" in fp for fp in fps)
    assert any("fallback_call" in fp and "default_hierarchy" in fp for fp in fps)
    assert any("param_default" in fp and ":cores" in fp for fp in fps)
    assert any("param_default" in fp and ":clock_hz" in fp for fp in fps)
    assert any("or_fallback" in fp for fp in fps)


def test_ag010_enforces_unidirectional_layer_dag_and_ignores_type_checking(tmp_path):
    proj = tmp_path / "repo"
    for rel, code in (
        ("mindie_agent/sim/schema/bad_l0.py", 'from mindie_agent.sim.backends import ascend\n'),
        ("mindie_agent/sim/primitives/bad_l1.py", 'from mindie_agent.sim.prediction.runtime import engine\n'),
        ("mindie_agent/sim/prediction/runtime/bad_l2.py", 'from mindie_agent.sim.prediction.operators import attention\n'),
        ("mindie_agent/sim/prediction/operators/demo/bad_l3.py", "from mindie_agent.sim import compose\n"),
        (
            "mindie_agent/sim/prediction/runtime/clean_l2.py",
            "from typing import TYPE_CHECKING\n"
            "from mindie_agent.sim.schema import hardware\n"
            "if TYPE_CHECKING:\n    from mindie_agent.sim import compose\n",
        ),
        ("mindie_agent/sim/compose.py", 'from mindie_agent.sim.prediction.operators import demo\n'),
    ):
        target = proj / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code, encoding="utf-8")
    ag010 = [v for v in arch_gov.scan_repository(proj) if v.rule == "AG010"]
    assert {v.path.as_posix() for v in ag010} == {
        "mindie_agent/sim/schema/bad_l0.py",
        "mindie_agent/sim/primitives/bad_l1.py",
        "mindie_agent/sim/prediction/runtime/bad_l2.py",
        "mindie_agent/sim/prediction/operators/demo/bad_l3.py",
    }


def test_ag008_blocks_expanded_shards_private_overflow_singletons_and_allows_arch40(tmp_path):
    proj = tmp_path / "repo"
    pred = proj / "mindie_agent" / "sim" / "prediction"
    ops = pred / "operators" / "demo"
    onb = proj / "mindie_agent" / "sim" / "onboarding"
    ops.mkdir(parents=True)
    onb.mkdir(parents=True)
    valid_rev, valid_sha = "a" * 40, "b" * 64
    (ops / "arch40.py").write_text(
        '"""Future ISA leaf.\n\nUpstream-ABI: aclnnDemoV40\n"""\n'
        "from mindie_agent.sim.schema.datapath import SourceRef\n"
        "STRATEGY = object()\n"
        f"SOURCES = (SourceRef('cann/ops', '{valid_rev}', 'src/v40.cpp', '{valid_sha}'),)\n",
        encoding="utf-8",
    )
    (pred / "bad_arch40.py").write_text("X = 1\n", encoding="utf-8")
    (pred / "leaf_sneak.py").write_text('from mindie_agent.sim.prediction.operators.demo import arch40\n', encoding="utf-8")
    for shard in ("x_helper.py", "x_part.py", "x_shard.py", "x_extra.py", "x_copy.py", "_overflow.py"):
        (pred / shard).write_text("X = 1\n", encoding="utf-8")
    (pred / "dup_singletons.py").write_text("class Engine:\n    pass\nclass ParallelSpec:\n    pass\n", encoding="utf-8")
    for idx in range(arch_gov.MAX_ONBOARDING_FILES + 1):
        (onb / f"step_{idx}.py").write_text("X = 1\n", encoding="utf-8")
    findings = arch_gov.scan_repository(proj)
    assert not any(v.path.as_posix().endswith("operators/demo/arch40.py") for v in findings)
    fps = {v.fingerprint for v in findings}
    assert any(v.rule == "AG001" and v.path.as_posix().endswith("bad_arch40.py") for v in findings)
    assert any(v.rule == "AG002" and v.path.as_posix().endswith("leaf_sneak.py") for v in findings)
    assert "AG008:shard_file:mindie_agent/sim/prediction/x_shard.py" in fps
    assert "AG008:shard_file:mindie_agent/sim/prediction/x_copy.py" in fps
    assert "AG008:private_shard_file:mindie_agent/sim/prediction/_overflow.py" in fps
    assert "AG008:duplicate_concept:mindie_agent/sim/prediction/dup_singletons.py:Engine" in fps
    assert "AG008:duplicate_concept:mindie_agent/sim/prediction/dup_singletons.py:ParallelSpec" in fps
    assert "AG008:onboarding_file_ceiling" in fps


def test_ag011_catches_unreachable_operator_modules_and_verifies_live_engine_reachability(tmp_path):
    proj = tmp_path / "repo"
    ops = proj / "mindie_agent" / "sim" / "prediction" / "operators"
    fam = ops / "demo"
    fam.mkdir(parents=True)
    hub = proj / "mindie_agent" / "sim" / "hub"
    hub.mkdir()
    (hub / "leaf_registry.py").write_text(
        'from mindie_agent.sim.prediction.operators.demo import wired\n', encoding="utf-8",
    )
    (fam / "__init__.py").write_text("", encoding="utf-8")
    (fam / "wired.py").write_text("VALUE = 1\n", encoding="utf-8")
    (fam / "orphan.py").write_text("VALUE = 2\n", encoding="utf-8")
    ag011 = [v for v in arch_gov.scan_repository(proj) if v.rule == "AG011"]
    assert [v.path.as_posix() for v in ag011] == ["mindie_agent/sim/prediction/operators/demo/orphan.py"]
    assert runtime_checks.verify_ag011_engine_reachability() == ()


def test_fail_closed_physical_defaults_across_geometry_memory_binding_loader_and_sealer(monkeypatch):

    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction import memory_traffic
    from mindie_agent.sim.prediction.operators.matrix.dense_leaf import matrix_critical_tile_area
    from mindie_agent.sim.prediction.program.binding import RecipeContext
    from mindie_agent.sim.primitives import loader as prim_loader
    from mindie_agent.sim.primitives import sealer as prim_sealer
    from mindie_agent.sim.schema.datapath import datapath_for_die
    from mindie_agent.sim.schema.hardware import Device

    arch = resolve_hardware_env("Ascend950DT_9582").microarch.value
    with pytest.raises(ValueError, match="active_pipe_units_must_be_positive_int"):
        arch.resolve_chip_rate(1.0, "per_aic", active_units=Slot.of(0))

    # The owner count changes the critical tile area without changing the matrix.
    assert matrix_critical_tile_area(128, 4096, 128, 128, 28) > matrix_critical_tile_area(
        128, 4096, 128, 128, 32,
    )
    assert matrix_critical_tile_area(128, 4096, 128, 128, 32) == matrix_critical_tile_area(
        128, 4096, 128, 128, 36,
    )

    (op,) = make_call("conv_prefill", {"lengths": [8], "conv_width": 128, "kernel": 4, "input_dtype": "bf16"}).ops
    spine, env, kernels, _ = runtime_checks._gdn_decode_probe(DefaultLeafFamilyRegistry())
    (conv,) = (kernel for recipe, kernel in kernels if recipe == CONV)
    with pytest.raises(ValueError, match="causal_conv_requires_die_microarch"):
        spine.lower_kernel(conv, replace(env.hardware, microarch=EMPTY_SLOT))

    with pytest.raises(ModelingError, match="machine_memory_hierarchy_missing"):
        memory_traffic.require_machine_memory_hierarchy(None)

    ctx = RecipeContext(
        op=op, work={}, resource_names={"vector": "r0:vector", "vec_issue": "r0:vec_issue"},
        rates={"r0:vector": 1e9, "r0:vec_issue": 1e9}, core_count=2, resource_units={"vector": 2},
    )
    with pytest.raises(ModelingError, match="bind_vector_clock_hz_missing"):
        ctx.bind_vector(())

    a5_table = prim_loader.load_primitives("Ascend950DT_9582")
    stripped_prims = {
        **a5_table.primitives,
        "P12_intracore_flag": replace(
            a5_table.primitives["P12_intracore_flag"], status="unmeasured", metrics={}
        ),
    }
    stripped_table = replace(a5_table, primitives=stripped_prims)
    no_clock_dp = datapath_for_die(Device(
        rank=0, memory_bytes=1024**3, compute_peaks=(("bf16", 1e12),),
        rates=(("hbm", 1e9), ("vector", 1e9)), buffers=(), compute_units=4,
    ))
    with pytest.raises(ModelingError, match="dispatch_envelope_clock_hz_missing"):
        prim_loader.resolve_dispatch_envelope(stripped_table, no_clock_dp)

    base_spec = prim_sealer.load_sku_hardware_spec("Ascend950DT_9582")
    undeclared_spec = {
        **base_spec,
        "link_bytes_per_s": EMPTY_SLOT, "host_h2d_bytes_per_s": EMPTY_SLOT,
        "host_d2h_bytes_per_s": EMPTY_SLOT, "host_rc_h2d_bytes_per_s": EMPTY_SLOT,
        "host_rc_d2h_bytes_per_s": EMPTY_SLOT,
    }
    monkeypatch.setattr(prim_sealer, "load_sku_hardware_spec", lambda _sku, *, profile=EMPTY_SLOT: undeclared_spec)
    sealed = prim_sealer.build_primitive_table_payload(
        sku="Ascend950DT_9582", cann_version="9.3.0",
        endpoint_alias="ep-test", campaign_id="camp-test", raw_measurements={},
    )
    assert sealed["provenance"]["calibrated"] is False
    assert sealed["primitives"]["P20_host_dma_sync"]["status"] == "unmeasured"
    for key in ("host_h2d_bytes_per_s", "host_d2h_bytes_per_s",
                "host_rc_h2d_bytes_per_s", "host_rc_d2h_bytes_per_s"):
        assert key not in sealed["primitives"]["P20_host_dma_sync"]["metrics"]
    assert sealed["primitives"]["P18_hccl_collective_band"]["status"] == "unmeasured"
    assert "link_bytes_per_s" not in sealed["primitives"]["P18_hccl_collective_band"]["metrics"]
    assert "peer_bytes_per_s" not in sealed["primitives"]["P19_direct_peer_window"]["metrics"]


def test_ag013_export_receipts_blocks_canned_prose_paths_targets_and_hybrid_labels(tmp_path):
    proj = tmp_path / "repo"
    exp = proj / "mindie_agent" / "sim" / "export"
    exp.mkdir(parents=True)

    # Failing fixtures covering all 4 new AG013 export receipt rules (including split strings & renamed tables).
    (exp / "bad_prose.py").write_text(
        'from types import MappingProxyType\n'
        '_CUSTOM_KERNEL_HINTS = {"matmul": "Tune Cube tiling and double buffer"}\n'
        '_RENAMED_MAP = MappingProxyType({"rmsnorm": "Use fused vector kernel"})\n'
        'def build_card(op, raw_map, source_ref, pct):\n'
        '    t1 = "目标 7" + "8% HBM L*"\n'
        '    t2 = f"L* 达成率 >= {pct}%"\n'
        '    t3 = "≥ 75% Cube"\n'
        '    p1 = "vllm_ascend/ops/linear.py"\n'
        '    p2 = source_ref or "vllm/ops/fused.py"\n'
        '    p3 = raw_map.get("source_ref", "cann/ops/norm.py")\n'
        '    g1 = "避免 ACLGraph 图断裂"\n'
        '    g2 = "AIV/CCU small packet"\n'
        '    g3 = "CCU / AIV mode"\n'
        '    k = op.ascend_kernel.lower()\n'
        '    kernel_action = _RENAMED_MAP.get(k, "Fallback prescriptive tuning prose")\n'
        '    action_note = ""\n'
        '    if k.endswith("norm"):\n'
        '        action_note = "Fuse vector epilogue"\n'
        '    framework_action = raw_map.get("fw") or "Register custom op in framework"\n'
        '    return (t1, t2, t3, p1, p2, p3, g1, g2, g3, kernel_action, action_note, framework_action)\n',
        encoding="utf-8",
    )

    # Clean passing fixture: factual measurements, verified SourceRef, token-alias table, arch-isolated labels.
    valid_rev, valid_sha = "a" * 40, "b" * 64
    (exp / "clean_receipts.py").write_text(
        'from mindie_agent.sim.schema.datapath import SourceRef\n'
        '_TOKEN_ALIASES = {"gemm": ("matmul", "mm")}\n'
        f'REF = SourceRef(repository="vllm-ascend", revision="{valid_rev}", '
        f'relative_path="vllm_ascend/ops/linear.py", source_sha256="{valid_sha}")\n'
        'def render_receipt(lstar_us: float, raw_note: str):\n'
        '    fmt = "0.0%"\n'
        '    meas = f"L*={lstar_us:.2f} us"\n'
        '    a5_lbl, a3_lbl = "A5 CCU", "A3 AIV"\n'
        '    kernel_action = raw_note or ""\n'
        '    return (fmt, meas, a5_lbl, a3_lbl, kernel_action, REF)\n',
        encoding="utf-8",
    )

    findings = [v for v in arch_gov.scan_repository(proj) if v.rule == "AG013"]
    assert {v.path.as_posix() for v in findings} == {"mindie_agent/sim/export/bad_prose.py"}
    fps = {v.fingerprint for v in findings}
    assert any("export_percent_target" in fp for fp in fps)
    assert any("export_source_path_guess" in fp for fp in fps)
    assert any("export_guidance_dispatch" in fp for fp in fps)
    assert any("export_unbound_guidance" in fp for fp in fps)
    assert any("aiv_ccu_hybrid" in fp for fp in fps)


def test_ag014_default_on_strict_catches_model_branches_and_allows_non_model_locals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    proj = tmp_path / "repo"
    pred = proj / "mindie_agent" / "sim" / "prediction"
    pred.mkdir(parents=True)

    # Positive cases: real model-name tokens and model identity comparisons MUST fail by default.
    (pred / "bad_model_branches.py").write_text(
        'def check_models(model, model_family: str, spec: "ModelSpec", raw: dict, tok: str) -> int:\n'
        '    if model.name == "aurora-dense-gqa":\n'
        '        return 1\n'
        '    if model_family == "zephyr-moe":\n'
        '        return 2\n'
        '    if spec.name == "nova-hybrid":\n'
        '        return 3\n'
        '    if raw["model"]["name"] == "unseen-v1":\n'
        '        return 4\n'
        '    if tok == "deepseek" or tok.startswith("qwen") or tok in {"gemma4", "minimax_m3", "step5"}:\n'
        '        return 5\n'
        '    if model.name == "deepseek_mtp":\n'
        '        return 6\n'
        '    return 0\n'
        'class Planner:\n'
        '    async def select(self, model_name: str) -> bool:\n'
        '        def nested() -> bool:\n'
        '            return model_name == "lumen-dense"\n'
        '        return nested()\n',
        encoding="utf-8",
    )

    # Negative cases: non-model local variables, hardware/op names, and upstream wire protocol enums MUST pass.
    (pred / "clean_non_model_locals.py").write_text(
        'WIRE_METHODS = frozenset({"deepseek_mtp", "qwen3_5_mtp", "qwen3_next_mtp"})\n'
        'def classify(event: dict, item: dict, profile: dict, op, spec, term, method: str) -> bool:\n'
        '    if event.get("name") == "Ascend Hardware" or event["name"] == "process_name":\n'
        '        return True\n'
        '    if item["name"] in {"weight", "q_scale", "k_scale", "v_scale"}:\n'
        '        return True\n'
        '    if profile["architecture"] in {"A2", "A3", "A5"}:\n'
        '        return True\n'
        '    family_name = str(getattr(op, "family", ""))\n'
        '    if family_name == "elementwise" or spec.name == "attention":\n'
        '        return True\n'
        '    if str(getattr(term, "name", "")).startswith("kda_"):\n'
        '        return True\n'
        '    return method in WIRE_METHODS\n',
        encoding="utf-8",
    )

    # Default scan_repository() enforces AG014 unconditionally (include_ag014=True by default).
    findings = [v for v in arch_gov.scan_repository(proj) if v.rule == "AG014"]
    assert {v.path.as_posix() for v in findings} == {"mindie_agent/sim/prediction/bad_model_branches.py"}
    fps = {v.fingerprint for v in findings}
    for expected_tok in (
        "aurora-dense-gqa", "zephyr-moe", "nova-hybrid", "unseen-v1",
        "deepseek", "qwen", "gemma4", "minimax_m3", "step5", "deepseek_mtp", "lumen-dense",
    ):
        assert any(expected_tok in fp for fp in fps), f"missing AG014 catch for {expected_tok!r}: {fps}"

    # Default CLI invocation (without --strict-ag014) hard-fails with 0 staged warnings.
    rc_default = arch_gov.main(["--root", str(proj)])
    out_default = capsys.readouterr().out
    assert rc_default == arch_gov.EXIT_VIOLATIONS
    assert "AG014" in out_default
    assert "staged warnings" not in out_default

    # Compatibility --strict-ag014 flag remains accepted and yields the exact same hard failure.
    rc_compat = arch_gov.main(["--root", str(proj), "--strict-ag014"])
    out_compat = capsys.readouterr().out
    assert rc_compat == arch_gov.EXIT_VIOLATIONS
    assert "staged warnings" not in out_compat

    # Removing the offending file leaves zero violations on the clean non-model fixture.
    (pred / "bad_model_branches.py").unlink()
    assert arch_gov.main(["--root", str(proj)]) == arch_gov.EXIT_OK
    assert "arch governance violations: 0" in capsys.readouterr().out
    assert arch_gov.main(["--root", str(proj), "--strict-ag014"]) == arch_gov.EXIT_OK
    assert "arch governance violations: 0" in capsys.readouterr().out

    # Real repository passes default-on AG014 with zero violations.
    assert arch_gov.scan_ag014(REPO_ROOT) == ()


def test_ag014_hardened_ast_edges_base_non_waiver_and_manifest_top_level(
    tmp_path: Path,
) -> None:
    import json

    proj = tmp_path / "repo"
    pred = proj / "mindie_agent" / "sim" / "prediction"
    pred.mkdir(parents=True)

    (pred / "tricky_evasions.py").write_text(
        'import re\n'
        'from mindie_agent.sim.schema.model import ModelSpec as MS\n'
        'T = {"qwen": 1}\n'
        'D = T\n'
        'R_KNOWN = re.compile("qwen")\n'
        'R_NEW = re.compile("aurora")\n'
        'def check_all(cfg: dict, s: MS, model) -> int:\n'
        '    if cfg["architectures"][0] == "FalconForCausalLM":\n'
        '        return 1\n'
        '    match cfg["architectures"][0]:\n'
        '        case "OrcaForCausalLM":\n'
        '            return 2\n'
        '    if getattr(s, "name") == "deepseek_mtp":\n'
        '        return 3\n'
        '    if D.get(model.name, 0) or D[model.name]:\n'
        '        return 4\n'
        '    if R_KNOWN.search(model.name) or R_NEW.search(model.name):\n'
        '        return 5\n'
        '    if model.name.casefold().startswith("zephyr"):\n'
        '        return 6\n'
        '    return 0\n',
        encoding="utf-8",
    )
    (pred / "clean_edges.py").write_text(
        'from pathlib import Path\n'
        '_SEED = {"qwen": 1}\n'
        'def check_path(parent: "ModelSpec", p: Path) -> bool:\n'
        '    reg = dict(_SEED)\n'
        '    reg["other"] = 2\n'
        '    return parent.layers > 0 and p.parent.name == "configs" and bool(reg)\n'
        'def provenance(model_name: str):\n'
        '    return schema.TemplateSourceRef(path=paths[model_name == "qwen"])\n',
        encoding="utf-8",
    )
    manifest = proj / "mindie_agent" / "sim" / "_data" / "stacks" / "vllm_ascend.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "supported_models": ["qwen3-32b"],
                "unmerged_pr_models": ["step-5-preview"],
                "bindings": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    findings = arch_gov.scan_ag014(proj)
    by_file: dict[str, set[str]] = {}
    for item in findings:
        by_file.setdefault(item.path.as_posix(), set()).add(item.fingerprint)

    assert "mindie_agent/sim/prediction/clean_edges.py" not in by_file
    py_fps = by_file["mindie_agent/sim/prediction/tricky_evasions.py"]
    for expected in (
        "falconforcausallm", "orcaforcausallm", "deepseek_mtp",
        "d:qwen", "qwen", "aurora", "zephyr",
    ):
        assert any(expected in fp for fp in py_fps), f"missing {expected!r}: {py_fps}"

    manifest_fps = by_file["mindie_agent/sim/_data/stacks/vllm_ascend.json"]
    assert manifest_fps == {
        "AG014:manifest_top_models:supported_models",
        "AG014:manifest_top_models:unmerged_pr_models",
    }

    # Differential --base subtraction must NEVER waive AG014 violations.
    assert arch_gov.new_violations(findings, findings) == findings


def test_ag008_cohesive_pipeline_allows_long_shallow_function_but_blocks_unmarked_or_deep(tmp_path):
    proj = tmp_path / "repo"
    pred = proj / "mindie_agent" / "sim" / "prediction"
    pred.mkdir(parents=True)
    padding = "\n".join(f"x_{idx} = {idx}" for idx in range(1810))
    body = "\n".join(f"    v = v + {idx}" for idx in range(155))
    deep_body = (
        "    if a:\n"
        "        for _ in b:\n"
        "            if c:\n"
        "                for _ in d:\n"
        "                    if e:\n"
        "                        for _ in f:\n"
        "                            if g:\n"
        "                                return 1\n"
        "    return 0\n"
    )
    (pred / "cohesive_mod.py").write_text(
        '"""[Role] Cohesive pipeline test module."""\n'
        f"{padding}\n"
        "def unmarked_long(v):\n"
        f"{body}\n"
        "    return v\n"
        "def marked_long(v):\n"
        '    """[Cohesive-Pipeline] Single-pass lowering pipeline."""\n'
        f"{body}\n"
        "    return v\n"
        "def marked_but_deep(a, b, c, d, e, f, g):\n"
        '    """[Cohesive-Pipeline] Deeply nested loop."""\n'
        f"{deep_body}",
        encoding="utf-8",
    )
    findings = arch_gov.scan_repository(proj)
    fps = {item.fingerprint for item in findings if item.rule == "AG008"}
    assert "AG008:fn_lines:mindie_agent/sim/prediction/cohesive_mod.py:unmarked_long" in fps
    assert "AG008:fn_lines:mindie_agent/sim/prediction/cohesive_mod.py:marked_long" not in fps
    assert "AG008:fn_depth:mindie_agent/sim/prediction/cohesive_mod.py:marked_but_deep" in fps


def test_ag018_export_import_firewall_blocks_static_lazy_relative_and_dynamic_imports(tmp_path):
    proj = tmp_path / "repo"
    exp = proj / "mindie_agent" / "sim" / "export"
    exp.mkdir(parents=True)
    (exp / "clean_view.py").write_text(
        '"""[Role] Pure read-only export view."""\n'
        "from mindie_agent.sim.prediction.results import StepEvaluation\n"
        "def render(step_eval: StepEvaluation) -> str:\n"
        "    return step_eval.graph_id\n",
        encoding="utf-8",
    )
    (exp / "bad_export.py").write_text(
        '"""[Role] Violates AG018 across all import forms."""\n'
        "import importlib\n"
        "import mindie_agent.sim.optimization.ladder\n"
        "from ..prediction.spine import default_spine\n"
        "from ..sweep import pd\n"
        "def lazy_leak(mod_name: str):\n"
        "    from mindie_agent.sim.stacks.vllm_ascend.speculative import build_va_serving_rules\n"
        "    from mindie_agent.sim.rewrite import schema\n"
        "    from mindie_agent.sim.api import evaluate_step\n"
        "    from mindie_agent.sim.reporting import build_export_bundle\n"
        '    importlib.import_module("mindie_agent.sim.prediction." + "spine")\n'
        '    __import__("mindie_agent.sim.optimization.codesign")\n'
        "    importlib.import_module(mod_name)\n"
        "    return build_va_serving_rules, schema, default_spine, pd, evaluate_step, build_export_bundle\n",
        encoding="utf-8",
    )
    findings = [v for v in arch_gov.scan_repository(proj) if v.rule == "AG018"]
    paths = {v.path.as_posix() for v in findings}
    assert paths == {"mindie_agent/sim/export/bad_export.py"}
    msgs = "\n".join(v.message for v in findings)
    for token in (
        'mindie_agent.sim.optimization.ladder',
        'mindie_agent.sim.prediction.spine',
        'mindie_agent.sim.stacks.vllm_ascend.speculative',
        'mindie_agent.sim.rewrite',
        'mindie_agent.sim.sweep',
        'mindie_agent.sim.api',
        'mindie_agent.sim.reporting',
        'mindie_agent.sim.optimization.codesign',
        "opaque dynamic import",
    ):
        assert token in msgs, f"missing AG018 violation for {token!r}:\n{msgs}"
    assert arch_gov.new_violations(findings, findings) == tuple(findings)
    assert arch_gov.filter_allowlisted(findings) == tuple(findings)


def test_ag019_single_primitive_table_owner_blocks_parallel_capacity_structs(tmp_path):
    proj = tmp_path / "repo"
    prim = proj / "mindie_agent" / "sim" / "primitives"
    opt = proj / "mindie_agent" / "sim" / "optimization"
    rew = proj / "mindie_agent" / "sim" / "rewrite"
    prim.mkdir(parents=True)
    opt.mkdir(parents=True)
    rew.mkdir(parents=True)

    # Canonical owner mindie_agent/sim/primitives/schema.py is permitted to define PrimitiveTable & UncertaintyBand.
    (prim / "schema.py").write_text(
        '"""[Role] Canonical PrimitiveTable SSOT."""\n'
        "class UncertaintyBand:\n"
        "    certified_upper_capacity: float\n"
        "class PrimitiveTable:\n"
        "    def certified_upper_capacity(self, pid: str, metric: str) -> float:\n"
        "        return 1.0\n",
        encoding="utf-8",
    )
    # Unrelated classes elsewhere remain allowed.
    (opt / "clean_contracts.py").write_text(
        '"""[Role] Clean optimization contract."""\n'
        "class BilinearContractionSpec:\n"
        "    pool_capacity_bytes: int\n",
        encoding="utf-8",
    )
    # Parallel named capacity tables, renamed duck-typed structs, protocols, and scale helpers must fail AG019.
    (opt / "bad_capacity.py").write_text(
        '"""[Role] Parallel capacity table violation."""\n'
        "from typing import Protocol\n"
        "_CAPACITY_UNIT_SCALE = {'b/s': 1}\n"
        "CapacityTable = object\n"
        "def normalize_capacity_per_second(v: float, u: str):\n"
        "    return v\n"
        "class PrimitiveCapacityEntry:\n"
        "    primitive_id: str\n"
        "    sim_rate_p50: float\n"
        "    certified_upper_capacity: float\n"
        "class PrimitiveCapacityTable:\n"
        "    entries: tuple\n"
        "class UpperCapacityProvider(Protocol):\n"
        "    def upper_capacity(self, pid: str) -> float | None: ...\n",
        encoding="utf-8",
    )
    (rew / "shadow_rates.py").write_text(
        '"""[Role] Renamed structural shadow capacity table."""\n'
        "class ShadowRates:\n"
        "    primitive_id: str\n"
        "    sim_rate_p50: float\n"
        "class ShadowProvider:\n"
        "    def upper_capacity(self, pid: str) -> float | None:\n"
        "        return None\n",
        encoding="utf-8",
    )

    findings = [v for v in arch_gov.scan_repository(proj) if v.rule == "AG019"]
    paths = {v.path.as_posix() for v in findings}
    assert paths == {
        "mindie_agent/sim/optimization/bad_capacity.py",
        "mindie_agent/sim/rewrite/shadow_rates.py",
    }
    msgs = "\n".join(v.message for v in findings)
    for token in (
        "class PrimitiveCapacityEntry",
        "class PrimitiveCapacityTable",
        "class UpperCapacityProvider",
        "alias _CAPACITY_UNIT_SCALE",
        "alias CapacityTable",
        "def normalize_capacity_per_second",
        "class ShadowRates",
        "class ShadowProvider",
    ):
        assert token in msgs, f"missing AG019 catch for {token!r}:\n{msgs}"
    assert arch_gov.new_violations(findings, findings) == tuple(findings)
    assert arch_gov.filter_allowlisted(findings) == tuple(findings)


def test_ag010_zero_upward_import_waivers_hard_locked(tmp_path, monkeypatch):
    assert frozenset() == runtime_checks._LEGACY_UPWARD_IMPORTS
    assert len(runtime_checks._LEGACY_UPWARD_IMPORTS) == 0

    proj = tmp_path / "repo"
    for rel, code in (
        (
            "mindie_agent/sim/templates/clean_l3.py",
            "from mindie_agent.sim.prediction.program import stages\n"
            "from mindie_agent.sim.prediction.runtime import engine\n",
        ),
        (
            "mindie_agent/sim/templates/bad_l3_up.py",
            'from mindie_agent.sim.stacks import registry\n',
        ),
        (
            "mindie_agent/sim/prediction/runtime/bad_l2_to_templates.py",
            'from mindie_agent.sim.templates import contracts\n',
        ),
    ):
        target = proj / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code, encoding="utf-8")

    ag010 = [v for v in arch_gov.scan_repository(proj) if v.rule == "AG010"]
    assert {v.path.as_posix() for v in ag010} == {
        "mindie_agent/sim/templates/bad_l3_up.py",
        "mindie_agent/sim/prediction/runtime/bad_l2_to_templates.py",
    }

    # Verify {templates, prediction.operators} cycle is rejected as an illegal package SCC.
    cyc = tmp_path / "cycle_repo"
    for rel, code in (
        ("mindie_agent/sim/templates/reg.py", 'from mindie_agent.sim.prediction.operators import demo\n'),
        ("mindie_agent/sim/prediction/operators/demo/__init__.py", 'from mindie_agent.sim.templates import reg\n'),
    ):
        target = cyc / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code, encoding="utf-8")
    cyc_fps = {v.fingerprint for v in arch_gov.scan_repository(cyc) if v.rule == "AG010"}
    assert 'AG010:package_scc:mindie_agent.sim.prediction.operators,mindie_agent.sim.templates' in cyc_fps

    # Hard-lock: any non-empty _LEGACY_UPWARD_IMPORTS must fail immediately.
    monkeypatch.setattr(
        runtime_checks,
        "_LEGACY_UPWARD_IMPORTS",
        frozenset({("mindie_agent/sim/schema/x.py", 'mindie_agent.sim.backends')}),
    )
    with pytest.raises(AssertionError, match="_LEGACY_UPWARD_IMPORTS is hard-locked empty"):
        arch_gov.scan_repository(proj)


MAX_LEGACY_PRIVATE_SHARDS = 13
_FORBIDDEN_REWRITE_ABI_SYMBOLS = frozenset({"ProbedAbiRegistry", "default_abi_registry"})


@pytest.mark.case_timeout(45)
def test_rewrite_shard_retirement_and_abi_import_firewall() -> None:
    import ast

    retired_shard = "mindie_agent/sim/rewrite/_oracle_prefetch.py"
    assert not (SIM_SRC_ROOT / retired_shard).exists()
    assert not (SIM_SRC_ROOT / "mindie_agent/sim/rewrite/algebra.py").exists()
    assert retired_shard not in runtime_checks._LEGACY_PRIVATE_SHARD_FILES
    assert len(runtime_checks._LEGACY_PRIVATE_SHARD_FILES) <= MAX_LEGACY_PRIVATE_SHARDS

    rewrite_dir = SIM_SRC_ROOT / "mindie_agent" / "sim" / "rewrite"
    for py_path in sorted(rewrite_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        rel = py_path.relative_to(SIM_SRC_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "_oracle_prefetch" not in alias.name, f"{rel} imports _oracle_prefetch"
                    assert "backends.abi_registry" not in alias.name, f"{rel} imports abi_registry"
                    if py_path.name == "oracle.py":
                        assert "catalog_replay" not in alias.name, f"{rel} imports catalog_replay"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = {alias.name for alias in node.names}
                assert "_oracle_prefetch" not in mod and "_oracle_prefetch" not in names, (
                    f"{rel} imports _oracle_prefetch"
                )
                assert "backends.abi_registry" not in mod and "abi_registry" not in names, (
                    f"{rel} imports abi_registry"
                )
                assert not (names & _FORBIDDEN_REWRITE_ABI_SYMBOLS), (
                    f"{rel} imports forbidden ABI symbols: {sorted(names & _FORBIDDEN_REWRITE_ABI_SYMBOLS)}"
                )
                if py_path.name == "oracle.py":
                    assert "catalog_replay" not in mod and "catalog_replay" not in names, (
                        f"{rel} imports catalog_replay"
                    )
            elif isinstance(node, ast.Call):
                fn = node.func
                call_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if call_name in {"import_module", "__import__"} and node.args and isinstance(node.args[0], ast.Constant):
                    target = str(node.args[0].value)
                    assert "_oracle_prefetch" not in target, f"{rel} dynamically imports _oracle_prefetch"
                    assert "abi_registry" not in target, f"{rel} dynamically imports abi_registry"
                    if py_path.name == "oracle.py":
                        assert "catalog_replay" not in target, f"{rel} dynamically imports catalog_replay"

    for py_path in sorted((SIM_SRC_ROOT / "mindie_agent" / "sim").rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        rel = py_path.relative_to(SIM_SRC_ROOT).as_posix()
        in_rewrite = py_path.parent == rewrite_dir
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "rewrite.algebra" not in alias.name, f"{rel} imports rewrite.algebra"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = {alias.name for alias in node.names}
                assert "rewrite.algebra" not in mod, f"{rel} imports rewrite.algebra"
                if in_rewrite and node.level >= 1:
                    assert mod != "algebra" and "algebra" not in names, f"{rel} imports relative .algebra"
                elif mod.endswith("rewrite"):
                    assert "algebra" not in names, f"{rel} imports rewrite.algebra"
            elif isinstance(node, ast.Call):
                fn = node.func
                call_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if call_name in {"import_module", "__import__"} and node.args and isinstance(node.args[0], ast.Constant):
                    assert "rewrite.algebra" not in str(node.args[0].value), f"{rel} dynamically imports rewrite.algebra"


def test_zero_lazy_none_contract_signatures_ast_ratchet() -> None:
    import ast

    def _parse(rel: str) -> ast.Module:
        path = SIM_SRC_ROOT / rel
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def _find_func(tree: ast.Module, name: str) -> ast.FunctionDef:
        matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        assert len(matches) == 1, f"expected single top-level def {name}, found {len(matches)}"
        return matches[0]

    def _param_info(fn: ast.FunctionDef, param: str) -> tuple[str, ast.expr | None]:
        pos_args = list(fn.args.args)
        pos_defs = [None] * (len(pos_args) - len(fn.args.defaults)) + list(fn.args.defaults)
        for arg, default in zip(pos_args + list(fn.args.kwonlyargs), pos_defs + list(fn.args.kw_defaults), strict=True):
            if arg.arg == param:
                ann = ast.unparse(arg.annotation) if arg.annotation is not None else ""
                return ann, default
        raise AssertionError(f"parameter {param!r} missing from {fn.name}")

    def _assert_strict_param(fn: ast.FunctionDef, param: str, expected_ann: str) -> None:
        ann, default = _param_info(fn, param)
        assert ann == expected_ann, f"{fn.name}.{param} annotation={ann!r}, expected {expected_ann!r}"
        assert "None" not in ann and "Optional" not in ann and "Any" not in ann
        assert default is None, f"{fn.name}.{param} must be strictly required (found default {ast.unparse(default)!r})"

    # 1. FiveLevelReport required non-Optional dual-track fields.
    ladder_tree = _parse("mindie_agent/sim/optimization/ladder.py")
    report_cls = next(n for n in ladder_tree.body if isinstance(n, ast.ClassDef) and n.name == "FiveLevelReport")
    fields = {
        stmt.target.id: (ast.unparse(stmt.annotation), stmt.value)
        for stmt in report_cls.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    }
    for fname, expected in (
        ("global_dual_certificate", "OptimalityCertificate"),
        ("global_dual_subgradient", "DualSubgradientReport"),
        ("dual_track_bounds", "DualTrackBoundSummary"),
    ):
        ann, val = fields[fname]
        assert ann == expected and "None" not in ann and "Optional" not in ann
        assert val is None, f"FiveLevelReport.{fname} must have no default value"

    # 2. frontend/ports.py mandatory RuntimeQuantPlan & deleted quant_plan is None branch.
    ports_tree = _parse("mindie_agent/sim/prediction/frontend/ports.py")
    for fn_name in ("build_semantic_regions", "_attach_state_slots", "_layer_context_maps"):
        _assert_strict_param(_find_func(ports_tree, fn_name), "quant_plan", "RuntimeQuantPlan")
    for node in ast.walk(ports_tree):
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "quant_plan":
            assert not any(isinstance(c, ast.Constant) and c.value is None for c in node.comparators), (
                "ports.py must not contain quant_plan is None / is not None fallback branches"
            )

    # 3. dual_cert.py & dual_bound.py mandatory PrimitiveTable.
    dual_cert_tree = _parse("mindie_agent/sim/rewrite/dual_cert.py")
    for fn_name in (
        "build_global_pre_lowering_inputs",
        "solve_global_pre_lowering_bound",
        "compute_global_compulsory_lower_bound_ns",
    ):
        _assert_strict_param(_find_func(dual_cert_tree, fn_name), "primitive_table", "PrimitiveTable")
    dual_bound_tree = _parse("mindie_agent/sim/optimization/dual_bound.py")
    _assert_strict_param(_find_func(dual_bound_tree, "certify_global_pre_lowering_bound"), "primitive_table", "PrimitiveTable")

    # 4. fusion_witness.py strict PrimitiveTable, datapath, budgets, and scenario_context (zero _resolve_datapath).
    fw_tree = _parse("mindie_agent/sim/optimization/fusion_witness.py")
    assert not any(isinstance(n, ast.FunctionDef) and n.name == "_resolve_datapath" for n in fw_tree.body)
    gen_fn = _find_func(fw_tree, "generate_forward_witness_candidates")
    _assert_strict_param(gen_fn, "datapath", "DatapathCapabilitySpec")
    _assert_strict_param(gen_fn, "aic_budget", "int")
    _assert_strict_param(gen_fn, "aiv_budget", "int")
    _assert_strict_param(_find_func(fw_tree, "evaluate_forward_witnesses"), "primitive_table", "PrimitiveTable")
    mm_fn = _find_func(fw_tree, "validate_megamoe_hardware_contract")
    _assert_strict_param(mm_fn, "aic_budget", "int")
    _assert_strict_param(mm_fn, "aiv_budget", "int")
    discovery = _find_func(fw_tree, "_discover_executable_witnesses")
    _assert_strict_param(discovery, "context", "_WitnessScenarioContext")
    _assert_strict_param(_find_func(fw_tree, "_sibling_merge_candidates"), "scenario_context", "_WitnessScenarioContext")
    assert any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == discovery.name and any(isinstance(arg, ast.Name) and arg.id == "scen_ctx" for arg in node.args)
        for node in ast.walk(gen_fn)
    )


_FORBIDDEN_FRAMEWORK_SOLVER_MODS = frozenset({
    'mindie_agent.sim.rewrite.algebra',
    "rewrite.algebra",
    'mindie_agent.sim.rewrite.catalog_replay',
    "rewrite.catalog_replay",
})
_FORBIDDEN_FRAMEWORK_SOLVER_SYMBOLS = frozenset({
    "algebra",
    "catalog_replay",
    "discover_algebraic_rewrites_for_ops",
    "classify_op_traits",
    "DEFAULT_SHIPPING_STACK_PASSES",
    "pinned_abi_version",
    "_verify_mainline_fuse_region",
    "_build_direct_region_abi_query",
    "pending_verdicts",
    "register_verdict",
    "_bind_verified_plan",
    "classify_abi_query",
})


def test_framework_solver_rewrite_algebra_and_recipe_ast_firewall() -> None:
    """Pass 4.2b-2b: framework_solver has zero algebra/catalog_replay imports, zero .recipe matching, zero direct ABI verify."""
    import ast

    solver_path = SIM_SRC_ROOT / "mindie_agent" / "sim" / "optimization" / "framework_solver.py"
    tree = ast.parse(solver_path.read_text(encoding="utf-8"), filename=str(solver_path))
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(tok in alias.name for tok in _FORBIDDEN_FRAMEWORK_SOLVER_MODS), alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not any(tok in mod for tok in _FORBIDDEN_FRAMEWORK_SOLVER_MODS), mod
            for alias in node.names:
                assert alias.name not in _FORBIDDEN_FRAMEWORK_SOLVER_SYMBOLS, f"{mod}.{alias.name}"
                imported_names.add(alias.name)
        elif isinstance(node, ast.Name):
            assert node.id not in _FORBIDDEN_FRAMEWORK_SOLVER_SYMBOLS, node.id
        elif isinstance(node, ast.Attribute):
            assert node.attr != "recipe", "framework_solver.py must not perform .recipe matching (AG020-B)"
            assert node.attr not in _FORBIDDEN_FRAMEWORK_SOLVER_SYMBOLS, node.attr
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                assert fn.attr != "verify", "framework_solver.py must delegate ABI checks strictly to abi_attribution"
            call_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if call_name in {"import_module", "__import__"} and node.args and isinstance(node.args[0], ast.Constant):
                target = str(node.args[0].value)
                assert not any(tok in target for tok in _FORBIDDEN_FRAMEWORK_SOLVER_MODS), target
    assert "generate_forward_witness_candidates" in imported_names
    assert any(
        isinstance(node, ast.ImportFrom) and node.module == "abi_attribution" and node.level == 1
        and any(alias.name == "tag_discovered_fusions" for alias in node.names)
        for node in ast.walk(tree)
    )

    attribution_path = solver_path.with_name("abi_attribution.py")
    attribution = ast.parse(attribution_path.read_text(encoding="utf-8"), filename=str(attribution_path))
    assert any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tag_discovered_fusions"
        for node in ast.walk(tree)
    )
    for caller, callee in (("tag_discovered_fusions", "tag_framework_fusion"),
                           ("tag_framework_fusion", "classify_abi_query")):
        function = next(node for node in attribution.body if isinstance(node, ast.FunctionDef) and node.name == caller)
        assert any(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == callee
            for node in ast.walk(function)
        ), (caller, callee)


def test_ag020_reverse_pattern_guessing_recipe_and_abi_firewall(tmp_path) -> None:
    """Pass 4.2b-3b: AG020-A/B/C permanent zero-allowlist AST & import firewall and monotonic concept owners."""
    proj = tmp_path / "repo"
    rew = proj / "mindie_agent" / "sim" / "rewrite"
    opt = proj / "mindie_agent" / "sim" / "optimization"
    pred = proj / "mindie_agent" / "sim" / "prediction"
    for directory in (rew, opt, pred):
        directory.mkdir(parents=True)

    # Clean allowed files: forward catalog_replay symbols, structural classify_op_traits,
    # abi_attribution.py (.recipe + abi_registry both allowed), non-semantic .recipe checks, and prediction/.
    (rew / "verify.py").write_text(
        '"""[Role] Structural commutativity helper."""\n'
        "from mindie_agent.sim.rewrite.catalog_replay import (\n"
        "    bind_catalog_recipe, replay_catalog_binding, streamk_crossing_partials,\n"
        ")\n"
        "def classify_op_traits(op):\n"
        "    return op.family\n",
        encoding="utf-8",
    )
    (rew / "clean_oracle.py").write_text(
        '"""[Role] Non-semantic recipe book checks."""\n'
        "def check(op):\n"
        '    r = str(op.recipe or "").strip()\n'
        '    return r.startswith("rewrite_formula:") or op.recipe in {"gemm", "aclnnMatmul"}\n',
        encoding="utf-8",
    )
    (opt / "abi_attribution.py").write_text(
        '"""[Role] One-way read-only ABI attribution."""\n'
        "from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry, default_abi_registry\n"
        "def classify(op):\n"
        '    return "swiglu" in op.recipe and op.recipe.startswith("flash_mla")\n',
        encoding="utf-8",
    )
    (pred / "clean_op.py").write_text(
        '"""[Role] Prediction layer outside AG020-B/C scope."""\n'
        'def ok(op):\n    return "rmsnorm" in op.recipe\n',
        encoding="utf-8",
    )

    # AG020-A violations: deleted modules, deleted reverse catalog_replay symbols, discovery defs, token/FLOP tables.
    (pred / "bad_ag020_a.py").write_text(
        '"""[Role] Violates AG020-A."""\n'
        "import importlib\n"
        "import mindie_agent.sim.rewrite.algebra\n"
        "from mindie_agent.sim.rewrite import _oracle_prefetch\n"
        "from mindie_agent.sim.rewrite.catalog_replay import select_catlass_candidates, _infer_dsl_problem\n"
        "_NONLINEAR_RECIPE_TOKENS = frozenset({'swiglu'})\n"
        "_SEMANTIC_ATTN_FLOPS = 1\n"
        "_DSL_RECIPE_ALIAS = {}\n"
        "def discover_algebraic_rewrites_for_ops():\n    return ()\n"
        "def match_law4_moe():\n    return None\n"
        "def locate_moe_dispatch_combine_frame():\n    return None\n"
        "def discover_gmm_act_pairs():\n    return ()\n"
        "def rerun_canonical_law_abi_query():\n    return None\n"
        "def _catlass_proposals():\n    return ()\n"
        "def dyn():\n"
        '    return importlib.import_module("mindie_agent.sim.rewrite." + "algebra")\n',
        encoding="utf-8",
    )
    # AG020-B + AG020-C violations in rewrite/ and optimization/fusion_witness.py.
    (rew / "bad_ag020_bc.py").write_text(
        '"""[Role] Violates AG020-B and AG020-C."""\n'
        "import importlib, re\n"
        "from ..backends import abi_registry\n"
        "from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry\n"
        "def guess(op):\n"
        "    r = (op.recipe or '').lower()\n"
        '    a = "swiglu" in op.recipe\n'
        '    b = r == "megamoe"\n'
        '    c = op.recipe in {"rmsnorm", "qkv"}\n'
        '    d = op.recipe.startswith("flash_mla") or r.endswith("gmm")\n'
        '    e = re.search(r"mla_prolog|mc2", op.recipe) or re.match("dispatch_ffn_combine", r)\n'
        '    importlib.import_module("mindie_agent.sim.backends." + "abi_registry")\n'
        "    return (abi_registry, ProbedAbiRegistry, a, b, c, d, e)\n",
        encoding="utf-8",
    )
    (opt / "fusion_witness.py").write_text(
        '"""[Role] Violates AG020-B and AG020-C in fusion_witness."""\n'
        "import mindie_agent.sim.backends.abi_registry\n"
        "from mindie_agent.sim.backends.abi_registry import default_abi_registry\n"
        "def bad(op):\n"
        '    return "flash_kda" in op.recipe and default_abi_registry()\n',
        encoding="utf-8",
    )

    findings = [v for v in arch_gov.scan_repository(proj) if v.rule == "AG020"]
    assert {v.path.as_posix() for v in findings} == {
        "mindie_agent/sim/prediction/bad_ag020_a.py",
        "mindie_agent/sim/rewrite/bad_ag020_bc.py",
        "mindie_agent/sim/optimization/fusion_witness.py",
    }
    msgs = "\n".join(v.message for v in findings)
    for token in (
        'AG020-A forbidden import mindie_agent.sim.rewrite.algebra',
        'AG020-A forbidden import mindie_agent.sim.rewrite._oracle_prefetch',
        "AG020-A forbidden reverse-guessing import select_catlass_candidates",
        "AG020-A forbidden reverse-guessing import _infer_dsl_problem",
        "AG020-A forbidden constant _NONLINEAR_RECIPE_TOKENS",
        "AG020-A forbidden constant _SEMANTIC_ATTN_FLOPS",
        "AG020-A forbidden constant _DSL_RECIPE_ALIAS",
        "AG020-A forbidden reverse-guessing def discover_algebraic_rewrites_for_ops",
        "AG020-A forbidden reverse-guessing def match_law4_moe",
        "AG020-A forbidden reverse-guessing def locate_moe_dispatch_combine_frame",
        "AG020-A forbidden reverse-guessing def discover_gmm_act_pairs",
        "AG020-A forbidden reverse-guessing def rerun_canonical_law_abi_query",
        "AG020-A forbidden reverse-guessing def _catlass_proposals",
        "AG020-A forbidden dynamic import 'mindie_agent.sim.rewrite.algebra'",
        "AG020-B .recipe semantic compare (swiglu)",
        "AG020-B .recipe semantic compare (megamoe)",
        "AG020-B .recipe semantic compare (qkv, rmsnorm)",
        "AG020-B .recipe.startswith semantic match (flash_mla)",
        "AG020-B .recipe.endswith semantic match (gmm)",
        "AG020-B re.search on .recipe (mc2, mla_prolog)",
        "AG020-B re.match on .recipe (dispatch_ffn_combine)",
        "AG020-B .recipe semantic compare (flash_kda)",
        'AG020-C forbidden abi_registry import mindie_agent.sim.backends.abi_registry',
        'AG020-C forbidden abi_registry import from mindie_agent.sim.backends.abi_registry',
        "AG020-C forbidden dynamic abi_registry import 'mindie_agent.sim.backends.abi_registry'",
    ):
        assert token in msgs, f"missing AG020 catch for {token!r}:\n{msgs}"
    # Zero-allowlist & non-waivable under differential --base subtraction.
    assert arch_gov.filter_allowlisted(findings) == tuple(findings)
    assert arch_gov.new_violations(findings, findings) == tuple(findings)
    # Monotonic Pass 4 CANONICAL_CONCEPT_OWNERS lock.
    for sym, owner in (
        ("SemanticRegion", "mindie_agent/sim/schema/subgraphs.py"),
        ("SemanticRegionGraph", "mindie_agent/sim/schema/subgraphs.py"),
        ("StateSlotRef", "mindie_agent/sim/schema/subgraphs.py"),
        ("TensorShardingSpec", "mindie_agent/sim/ir/linear_sharding.py"),
        ("ReshardAction", "mindie_agent/sim/ir/linear_sharding.py"),
        ("derive_reshard", "mindie_agent/sim/ir/linear_sharding.py"),
        ("DualTrackBoundSummary", "mindie_agent/sim/schema/scenario.py"),
        ("EngineeringAttributionRecord", "mindie_agent/sim/schema/scenario.py"),
        ("PhysicalFeasibilityVerdict", "mindie_agent/sim/schema/scenario.py"),
        ("ResolvedLayerGeometry", "mindie_agent/sim/schema/scenario.py"),
        ("resolve_layer_geometry", "mindie_agent/sim/schema/scenario.py"),
        ("OperatorAbiValidator", "mindie_agent/sim/backends/abi_registry.py"),
        ("certify_global_pre_lowering_bound", "mindie_agent/sim/optimization/dual_bound.py"),
    ):
        assert arch_gov.CANONICAL_CONCEPT_OWNERS[sym] == (owner,)
