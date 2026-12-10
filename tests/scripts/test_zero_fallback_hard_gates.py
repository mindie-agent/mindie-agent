# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of the Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for scripts/ci/check_zero_fallback_hard_gates.py (ZH001..ZH008)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from textwrap import dedent

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci" / "check_zero_fallback_hard_gates.py"


def _load_gate():
    spec = importlib.util.spec_from_file_location("check_zero_fallback_hard_gates", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_zh001_bans_sunsetted_310p_and_two_skins_comments() -> None:
    gate = _load_gate()
    hits = gate.scan_file_content(
        "mindie_agent/sim/hub/abi_resolver.py",
        '_RESHAPE_AND_CACHE = _Abi("torch_npu.npu_reshape_and_cache")\n',
        root=ROOT,
    )
    assert any(h.rule == "ZH001" and "npu_reshape_and_cache" in h.symbol for h in hits)

    json_hits = gate.scan_file_content(
        "mindie_agent/sim/_data/abi/cann_abi_matrix_a5.json",
        '{"notes": "The catalog ID names the reshape-and-cache operation."}\n',
        root=ROOT,
    )
    assert any(h.rule == "ZH001" for h in json_hits)


def test_zh002_catches_abi_v4_vs_v5_lie() -> None:
    gate = _load_gate()
    bad_matrix = json.dumps(
        {
            "entries": [
                {
                    "entry_id": "a5_bad_qmm",
                    "abi_id": "aclnnQuantMatmulV4",
                    "symbol_or_kernel": "aclnnQuantMatmulV5",
                    "available_on_device": False,
                }
            ]
        }
    )
    hits = gate.scan_file_content(
        "mindie_agent/sim/_data/abi/cann_abi_matrix_a5.json",
        bad_matrix,
        root=ROOT,
    )
    assert any(h.rule == "ZH002" and "V4" in h.message and "V5" in h.message for h in hits)


def test_zh003_enforces_opspec_precision_abi_and_non_empty_dtype() -> None:
    gate = _load_gate()
    bad = 'def build():\n    return OpSpec(op_id="q_proj", dtype="")\n'
    hits = gate.scan_file_content("mindie_agent/sim/catalog/bad.py", bad, root=ROOT)
    rules = [(h.rule, h.symbol) for h in hits]
    assert ("ZH003", "OpSpec") in rules
    assert ("ZH003", "OpSpec.dtype") in rules

    good = 'def build(pabi):\n    return OpSpec(op_id="q_proj", dtype="bf16", precision_abi=pabi)\n'
    good_hits = gate.scan_file_content("mindie_agent/sim/catalog/good.py", good, root=ROOT)
    assert not [h for h in good_hits if h.rule == "ZH003"]


def test_zh004_and_zh005_catch_hidden_defaults_and_allow_b3c_guards() -> None:
    gate = _load_gate()
    bad = (
        'DEFAULT_FALLBACK_DTYPE = "bf16"\n'
        "def _fallback_direct_band(meta, dtype):\n"
        '    d = meta.get("beta_dtype", "bf16")\n'
        '    p = dtype or "ring"\n'
        "    try:\n"
        "        return resolve(d, p)\n"
        "    except ModelingError:\n"
        '        return "analytical"\n'
    )
    hits = gate.scan_file_content("mindie_agent/sim/hub/bad_lower.py", bad, root=ROOT)
    found_rules = {h.rule for h in hits}
    assert "ZH004" in found_rules
    assert "ZH005" in found_rules

    # Verified B3-C guard `_check_host_fallback` must NOT trigger ZH004.
    guard_src = "def _check_host_fallback(mode):\n    if mode == 'host':\n        raise RuntimeError('forbidden')\n"
    guard_hits = gate.scan_file_content(
        "mindie_agent/profiler/bench/subgraph_runtime.py",
        guard_src,
        root=ROOT,
    )
    assert not [h for h in guard_hits if h.rule == "ZH004"]


def test_zh006_catches_mocks_and_synthetic_fakes() -> None:
    gate = _load_gate()
    bad_test = (
        "from unittest.mock import MagicMock\n"
        "class FakeRunner:\n"
        "    pass\n"
        "class _StubBuilder:\n"
        "    pass\n"
        "class _HelperRunner:\n"
        "    pass\n"
        "def test_x(monkeypatch):\n"
        "    monkeypatch.setattr('os.name', 'posix')\n"
        "    _ = MagicMock()\n"
    )
    hits = gate.scan_file_content("tests/sim/test_bad_mock.py", bad_test, root=ROOT)
    syms = {h.symbol for h in hits if h.rule == "ZH006"}
    assert syms == {"unittest.mock", "FakeRunner", "_StubBuilder", "monkeypatch.setattr", "MagicMock"}


def test_zh005_catches_conditional_swallow_guard() -> None:
    gate = _load_gate()
    sneaky = (
        "def lower_op():\n"
        "    try:\n"
        "        return lower_collective()\n"
        "    except ModelingError as exc:\n"
        "        if not str(exc).startswith('collective_band_missing'):\n"
        "            raise\n"
    )
    hits = gate.scan_file_content("mindie_agent/sim/prediction/collectives/protocol.py", sneaky, root=ROOT)
    assert any(h.rule == "ZH005" for h in hits)


def test_zh007_catches_empty_p18_and_null_p15() -> None:
    gate = _load_gate()
    bad_prim = json.dumps(
        {
            "primitives": {
                "P18_hccl_collective_band": {"parameters": {"group_max": 2, "curves_by_topology": {}}},
                "P15_rts_stars": {
                    "metrics": {
                        "aic_first_issue_ns": {"bound_kind": "latency_lower"},
                        "host_submit_burst_ns": {"bound_kind": "latency_lower", "p50": None},
                    }
                },
            }
        }
    )
    hits = gate.scan_file_content(
        "mindie_agent/sim/_data/primitives/arch22_a3_9362.json",
        bad_prim,
        root=ROOT,
    )
    syms = {h.symbol for h in hits if h.rule == "ZH007"}
    assert {
        "P18_hccl_collective_band.group_max",
        "P18_hccl_collective_band.curves_by_topology",
        "P15_rts_stars.aic_first_issue_ns",
        "P15_rts_stars.host_submit_burst_ns",
    } <= syms


def test_zh008_catches_xray12_physics_and_accounting_bugs() -> None:
    gate = _load_gate()
    h1 = gate.scan_file_content(
        "mindie_agent/sim/schema/export_format.py",
        'EXPOSED_BUCKET_MAP = {"launch": "host_bubble"}\n',
        root=ROOT,
    )
    assert any(h.rule == "ZH008" for h in h1)

    h2 = gate.scan_file_content(
        "mindie_agent/sim/export/comparison.py",
        "def f(aft_ns, raw_aft_ns):\n    return aft_ns - raw_aft_ns\n",
        root=ROOT,
    )
    assert any(h.rule == "ZH008" for h in h2)

    h3 = gate.scan_file_content(
        "mindie_agent/sim/hub/roofline.py",
        "def _matrix_dram_floor(arch, b):\n    return max(0, b - arch.l2_bytes)\n",
        root=ROOT,
    )
    assert any(h.rule == "ZH008" for h in h3)


def test_zh009_counts_tests_and_asserts_against_gutting(tmp_path: Path) -> None:
    import subprocess

    gate = _load_gate()
    rich = "\n".join(f"def test_{i}():\n    assert {i} == {i}\n    assert {i} + 1 > 0\n" for i in range(10))
    gutted = "def test_0():\n    assert True\n    assert 1\n"
    bt, ba = gate._count_tests_and_asserts(rich)
    ct, ca = gate._count_tests_and_asserts(gutted)
    assert bt == 10 and ba == 20
    assert ct == 1 and ca == 0  # trivial `assert True` / `assert 1` do not count
    assert ct < int(bt * 0.8) and ca < int(ba * 0.7)

    # Verify end-to-end diff-ratchet catches both test gutting and test file deletion
    repo = tmp_path / "repo"
    (repo / "tests" / "unit").mkdir(parents=True)
    f_gut = repo / "tests" / "unit" / "test_gutted.py"
    f_del = repo / "tests" / "unit" / "test_deleted.py"
    f_gut.write_text(rich, encoding="utf-8")
    f_del.write_text(rich, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "base"], check=True)

    f_gut.write_text(gutted, encoding="utf-8")
    f_del.unlink()
    changed = gate._changed_files(repo, "HEAD")
    hits = gate.scan_diff_ratchet(repo, repo, changed, "HEAD", allowed_rules={"ZH009"})
    by_sym = {(h.path, h.symbol) for h in hits}
    assert ("tests/unit/test_gutted.py", "test_coverage_gutted") in by_sym
    assert ("tests/unit/test_deleted.py", "test_file_deleted") in by_sym


def test_anti_gaming_string_fold_and_hasattr_ternary_blocked() -> None:
    gate = _load_gate()
    h_split = gate.scan_file_content(
        "mindie_agent/sim/foo.py",
        'OP = "npu_" + "reshape_and_cache"\n',
        root=ROOT,
    )
    assert any(h.rule == "ZH001" for h in h_split)

    h_hasattr = gate.scan_file_content(
        "mindie_agent/sim/optimization/abi_attribution.py",
        'def f(s):\n    return s.case if hasattr(s, "case") else None\n',
        root=ROOT,
    )
    assert any(h.rule == "ZH004" for h in h_hasattr)

    h_ternary = gate.scan_file_content(
        "mindie_agent/sim/export/matrix_projection.py",
        'def g(dtype_name):\n    return dtype_name if dtype_name else "bf16"\n',
        root=ROOT,
    )
    assert any(h.rule == "ZH004" for h in h_ternary)


def test_zh010_bans_getattr_and_hasattr_on_domain_objects() -> None:
    gate = _load_gate()
    bad = (
        "def f(op, plan, field_name):\n"
        "    a = getattr(op, 'precision_abi', None)  # ALLOWED_REFLECT: ignored on 3-arg\n"
        "    b = getattr(plan, 'num_heads')\n"
        "    c = getattr(op, field_name)\n"
        "    d = hasattr(plan, 'kv_owner_layer_id')\n"
        "    return (a, b, c, d)\n"
    )
    hits = [h for h in gate.scan_file_content("mindie_agent/sim/sample.py", bad, root=ROOT) if h.rule == "ZH010"]
    assert len(hits) == 4

    ok = (
        "import subprocess\n"
        "def __getattr__(name):\n"
        "    return getattr(target_mod, name)\n"
        "def g(obj, names):\n"
        "    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)\n"
        "    vals = [getattr(obj, k) for k in names]  # ALLOWED_REFLECT: dataclass serialization\n"
        "    return flags, vals\n"
    )
    ok_hits = [h for h in gate.scan_file_content("mindie_agent/core/sample.py", ok, root=ROOT) if h.rule == "ZH010"]
    assert ok_hits == []


def test_zh004_catches_profiler_named_const_dtype_defaults() -> None:
    gate = _load_gate()
    src = (
        'FLOAT32 = "fp32"\n'
        'BFLOAT16 = "bf16"\n'
        "def f(case, raw_dtype):\n"
        '    dst = str(case.get("output_dtype", FLOAT32))\n'
        "    dt = raw_dtype or BFLOAT16\n"
        "    return dst, dt\n"
    )
    hits = [
        h for h in gate.scan_file_content("mindie_agent/profiler/bench/sample.py", src, root=ROOT)
        if h.rule == "ZH004"
    ]
    assert len(hits) == 2


@pytest.mark.parametrize("prefix", [
    "mindie_agent/sim", "mindie_agent/contracts", "mindie_agent/profiler",
    "mindie_agent/integrations", "scripts/dev",
])
def test_zh004_diff_flags_non_sensitive_contract_keys(tmp_path: Path, prefix: str) -> None:
    gate = _load_gate()
    path = f"{prefix}/reader.py"
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.write_text('connector = config.get("connector", "kv_handoff_v1")\n', encoding="utf-8")
    findings = gate.scan_diff_ratchet(tmp_path, tmp_path, [path], None)
    assert [item.rule for item in findings] == ["ZH004_DIFF_GET_DEFAULT"]


@pytest.mark.parametrize(("key", "expected"), [
    ("connector", {"ZH004_DIFF_GET_DEFAULT"}),
    ("dtype", {"ZH004", "ZH004_DIFF_GET_DEFAULT"}),
])
def test_zh004_diff_sees_changed_multiline_default(tmp_path: Path, key: str, expected: set[str]) -> None:
    gate = _load_gate()
    path = "mindie_agent/sim/reader.py"
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    old = f'result = config.get(\n    "{key}",\n    "bf16",\n)\n'
    target.write_text(old, encoding="utf-8")
    for args in (
        ("init", "-q"), ("add", path),
        ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "-qm", "base"),
    ):
        result = run_owned(ProcessSpec(("git", *args), Deadline.from_timeout(15), cwd=tmp_path))
        assert result.exit_code == 0, result.stderr
    assert gate.scan_diff_ratchet(tmp_path, tmp_path, [path], "HEAD") == []
    target.write_text(old.replace('"bf16"', '"float16"'), encoding="utf-8")
    findings = gate.scan_diff_ratchet(tmp_path, tmp_path, [path], "HEAD")
    assert {item.rule for item in findings} == expected
    assert {(item.line, item.end_line) for item in findings} == {(1, 4)}


def test_zh004_diff_exempts_accumulators_and_graph_adjacency() -> None:
    gate = _load_gate()
    source = dedent("""
        counts[k] = counts.get(k, 0) + 1
        totals[k] = totals.get(k, 0.0) + magnitude * count
        highs[k] = max(highs.get(k, 0), magnitude)
        lows[k] = min(lows.get(k, floor), magnitude)
        for node in TopologicalSorter(dependencies).static_order():
            predecessors = dependencies.get(node, ())
        other = adj.get(node, ())
        count = config.get("workers", 0) + 1
        plugins = config.get("plugins", ())
    """)
    findings = gate.scan_file_content("mindie_agent/sim/example.py", source)
    assert {item.snippet for item in findings} == {"config.get('workers', 0)", "config.get('plugins', ())"}


def test_zh004_diff_requires_validation_of_the_field_at_json_ingress() -> None:
    gate = _load_gate()
    path = "mindie_agent/integrations/reader.py"
    source = dedent("""
        # JSON_INGRESS_BOUNDARY: worker/1
        def decode(raw):
            connector = raw.get("connector", "kv_handoff_v1")
            if not isinstance(connector, str):
                raise ValueError("invalid connector")
            return connector

        def decode_count(raw):  # JSON_INGRESS_BOUNDARY: worker/1
            count = raw.get("workers", 1)
            if count < 1:
                raise ValueError("invalid worker count")
            return count

        def unvalidated(raw):  # JSON_INGRESS_BOUNDARY: worker/1
            if not isinstance(raw, dict):
                raise ValueError("invalid payload")
            return raw.get("connector", "kv_handoff_v1")
    """)
    findings = gate.scan_file_content(path, source)
    assert [(item.rule, item.symbol) for item in findings] == [("ZH004_DIFF_GET_DEFAULT", "unvalidated")]


@pytest.mark.parametrize("subtree", ["prediction", "hub", "ir", "stacks"])
def test_zh004_diff_forbids_ingress_markers_in_sim_internals(subtree: str) -> None:
    gate = _load_gate()
    source = dedent("""
        def decode(raw):  # JSON_INGRESS_BOUNDARY: worker/1
            connector = raw.get("connector", "kv_handoff_v1")
            assert isinstance(connector, str)
            return connector
    """)
    findings = gate.scan_file_content(f"mindie_agent/sim/{subtree}/reader.py", source)
    assert [(item.rule, item.symbol) for item in findings] == [
        ("ZH004_DIFF_GET_DEFAULT", "JSON_INGRESS_BOUNDARY"), ("ZH004_DIFF_GET_DEFAULT", "decode"),
    ]


def test_zh004_diff_full_scans_scripts_dev_without_changed_paths(tmp_path: Path) -> None:
    gate = _load_gate()
    target = tmp_path / "scripts/dev/check.py"
    target.parent.mkdir(parents=True)
    target.write_text('profile = config.get("profile", DEFAULT_PROFILE)\n', encoding="utf-8")
    findings = gate.scan_diff_ratchet(tmp_path, tmp_path, [], None)
    assert [item.path for item in findings] == ["scripts/dev/check.py"]
