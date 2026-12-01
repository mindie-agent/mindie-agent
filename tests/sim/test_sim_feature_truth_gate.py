# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


import json
from dataclasses import replace
from functools import partial

import pytest
from scripts.ci import check_sim_feature_truth as gate
from scripts.ci.check_sim_hub_dag import SIM_PATH

pytestmark = pytest.mark.tier0


def write(root, relative, content):
    path = root / SIM_PATH / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@pytest.fixture
def tree(tmp_path):
    sources = {
        "ir/feature_plan.py": 'CanonicalPassId = Literal["norm"]\n'
        'class ResolvedFeaturePlan:\n    mode: Literal["on", "off"]\n',
        "schema/case.py": "class Software:\n    enable_norm: bool = False\n",
        "hub/feature_resolver.py": 'FEATURE_REGISTRY = {"fused_norm": object(), "unused": object()}\n',
        "hub/graph_rewrite.py": 'def rewrite(plan, config):\n'
        '    return lower("fused_norm", "norm") if config.enable_norm and plan.mode else ()\n',
        "_data/stacks/shipping.json": '{"bindings":[{"feature_id":"fused_norm","lowering_pass_id":"norm"}]}',
        "public/report.py": "def report(receipt):\n    return receipt.feature_receipt.executed_feature_ids\n",
        "compose/ingress.py": 'cfg = {"additional_config": {"enable_mlapo": True}, "enable_eplb": True}\n',
        "_data/primitives/arch.json": '{"hbm_bandwidth_gbps": 64, "duration_us": 3}',
    }
    for path, body in sources.items():
        write(tmp_path, path, body)
    return tmp_path


@pytest.fixture
def oracle():
    on = gate.Execution(("fused",), (256,), ("main",), ("full",), (2.0,),
                        frozenset({"fused_norm", "unused"}), (("audited", "out of scope"),),
                        frozenset({"fused_norm", "unused"}), frozenset({"enable_mlapo"}),
                        frozenset({"enable_mlapo"}), True)

    def run(exclusions):
        if not exclusions:
            return on
        active = on.executed_ids.difference(exclusions)
        return replace(on, op_ids=("norm", "quant"), executed_ids=active, exported_ids=active)

    def reject(mutex):
        raise ValueError(f"{mutex}: invalid geometry")

    def regression():
        assert run(("fused_norm",)).op_ids == ("norm", "quant")

    cases = tuple(gate.Case(f"{track}/{role}", track, role, run) for track in sorted(gate.TRACKS)
                  for role in sorted(gate.ROLES))
    return gate.Oracle(dict.fromkeys(on.executed_ids, cases[0]), cases,
                       {code: partial(reject, code) for code in gate.MUTEX_IDS},
                       dict.fromkeys(gate.PURE_IDS, regression))


def rules(tree, mode="static", oracle=None, **kwargs):
    return {finding.rule for finding in gate.audit(tree, mode, oracle, **kwargs)}


def test_clean_tree_full_gate(tree, oracle):
    assert gate.audit(tree, "all", oracle) == []
    gate.self_test()


@pytest.mark.parametrize("feature,pass_id,detail", (
    ("unknown", "norm", "unknown feature_id"), ("fused_norm", "ghost", "unknown lowering_pass_id"),
    ("unused", "norm", "unconsumed feature"),
))
def test_f1_requires_registry_pass_and_consumer(tree, feature, pass_id, detail):
    write(tree, "_data/stacks/extra.json", json.dumps({"feature_id": feature, "lowering_pass_id": pass_id}))
    findings = gate.audit(tree, "static")
    assert any(item.rule == "F1" and detail in item.detail for item in findings)


@pytest.mark.parametrize("code", (
    "value = case.runtime.metadata", 'value = case["runtime"]["metadata"]',
    'k = rt.kernels\nvalue = k.get("sequence_parallel")',
    'value = meta.get("feature_track_report")', 'value = options.additional_config',
))
def test_f2_ratchet_and_final_seal(tree, oracle, code):
    write(tree, "prediction/operators/attention/new.py", code)
    assert "F2" not in rules(tree)
    assert rules(tree, "baseline", ratcheted_families=frozenset({"attention"})) == {"F2"}
    assert rules(tree, "all", oracle) == {"F2"}
    write(tree, "hub/evaluator.py", code)
    assert rules(tree) == {"F2"}


@pytest.mark.parametrize("code", (
    'additional_config = {"force_eplb": True}',
    'ctx["additional_config"] = {"enable_group_send": True}',
    'cfg = ctx.additional_config\ncfg.update(enable_mega_moe=True)',
    'extra = ctx.get("additional_config")\nextra.get("enable_eplb")',
    'launch(additional_config=dict(enable_eplb=True))',
))
def test_f3_checks_writes_and_reads_in_additional_config(tree, code):
    write(tree, "compose/bad.py", code)
    assert rules(tree) == {"F3"}


@pytest.mark.parametrize("path,code,rule", (
    ("cli/report.py", 'return_val = metadata["feature_track_report"]', "F4"),
    ("structure/view.py", 'text = (root / "_data" / "stacks" / "shipping.json").read_text()', "F4"),
    ("export/bundle.py", 'mechanism = "fused_norm"', "F5"),
    ("public/report.py", 'if request.exclude_optimizations:\n    reject()', "F5"),
    ("cli/compose.py", '_COMPOSE_PASSTHROUGH_KEYS = {"tp"}', "F6"),
    ("sweep/pd.py", 'par = parallel.to_dict()\nx = par.get("dcp")', "F6"),
    ("cli/report.py", 'extra = meta.get("script_compilation_config")', "F6"),
    ("schema/case.py", "class Software:\n    dead: bool = False", "F7"),
    ("_data/stacks/extra.json", '{"entries":[{"speedup_factor": 1.2}]}', "F8"),
    ("_data/unknown/extra.json", "{}", "F8"),
))
def test_static_failures(tree, path, code, rule):
    write(tree, path, code)
    assert rules(tree) == {rule}


def test_f9_requires_effect_and_feature_exclusion(tree, oracle):
    case = oracle.causal["fused_norm"]
    ignored = replace(case, run=lambda excluded: case.run(()))
    noop = replace(case, run=lambda excluded: replace(case.run(excluded), op_ids=case.run(()).op_ids))
    for bad in (ignored, noop):
        assert rules(tree, "behavioral", replace(oracle, causal={**oracle.causal, "fused_norm": bad})) == {"F9"}
    assert rules(tree, "behavioral", replace(oracle, causal={"fused_norm": case})) == {"F9"}


@pytest.mark.parametrize("change", (
    {"exported_ids": frozenset()}, {"unexecuted": (("unexplained", " "),)},
    {"parsed_flags": frozenset()}, {"codec_verified": False},
))
def test_f10_requires_receipt_and_codec_bijections(tree, oracle, change):
    case, *others = oracle.receipts
    bad = replace(case, run=lambda excluded: replace(case.run(excluded), **change))
    assert rules(tree, "behavioral", replace(oracle, receipts=(bad, *others))) == {"F10"}


def test_f11_checks_all_mutexes_and_executable_regressions(tree, oracle):
    def unrelated_rejection():
        raise ValueError("invalid argument")

    def regression():
        raise AssertionError("residual op is still present")

    mutex = {**oracle.mutex, "MX-01": lambda: None, "MX-02": unrelated_rejection}
    del mutex["MX-15"]
    bad = replace(oracle, mutex=mutex, regressions={**oracle.regressions, "PURE-011": regression})
    findings = gate.audit(tree, "behavioral", bad)
    assert {(item.rule, item.path) for item in findings} == {
        ("F11", "oracle"), ("F11", "MX-01"), ("F11", "MX-02"), ("F11", "PURE-011"),
    }
