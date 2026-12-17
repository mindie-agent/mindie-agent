# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise string-key probing independently of the protected typing baseline."""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

import pytest
from scripts.ci import check_sim_total_typing as gate

_PATH = f"{gate.SIM_PATH}/prediction/report.py"
_MODE = "--check-string-dict-probing"


def _sites(source: str, path: str = _PATH) -> list[gate.Finding]:
    return gate.string_dict_sites(path, dedent(source))


@pytest.mark.parametrize(("expression", "rules"), [
    ('row.get("a") or row.get("b")', ["STRING_DICT_OR", "STRING_DICT_GET"]),
    ('cfg.get("tp") or 1', ["STRING_DICT_OR"]),
    ('row.get("a", 0) or row.get("b") or 3', ["STRING_DICT_OR", "STRING_DICT_OR"]),
    ('row.get("key", row.get("legacy"))', ["STRING_DICT_GET", "STRING_DICT_GET"]),
    ('self.report.get("limiting_constraint")', ["STRING_DICT_GET"]),
    ('(row.get("x") or row.get("y")) or 0', ["STRING_DICT_OR", "STRING_DICT_OR"]),
    ('row.get("a" "b", False)', ["STRING_DICT_GET"]),
    ("isinstance(row, dict)", ["STRING_DICT_SHAPE"]),
    ("isinstance(row, (list, (Mapping, dict)))", ["STRING_DICT_SHAPE"]),
    ("isinstance(row, dict | str)", ["STRING_DICT_SHAPE"]),
    ("isinstance(row, collections.abc.Mapping)", ["STRING_DICT_SHAPE"]),
])
def test_business_probes(expression: str, rules: list[str]) -> None:
    sites = _sites(f"class Report:\n    def read(self, row):\n        return {expression}\n")
    assert [site.rule for site in sites] == rules
    assert all(site.path == _PATH and site.line == 3 and site.qualname == "Report.read" for site in sites)


def test_mapping_aliases_and_non_mapping_isinstance() -> None:
    sites = _sites("""
        from builtins import isinstance as check
        from collections.abc import Mapping as Record
        import typing as t
        check(value, (str, Record))
        isinstance(value, t.Mapping)
        isinstance(value, (str, list, tuple))
        isinstance(value, Report)
    """)
    assert [site.rule for site in sites] == ["STRING_DICT_SHAPE"] * 2


def test_static_tables_have_to_be_declared_at_module_scope() -> None:
    sites = _sites("""
        import typing as t
        from types import MappingProxyType as Frozen
        _RATES: t.Final[dict[str, int]] = {"read": 2}
        RANK_2 = Frozen({"read": 3})
        UNDECLARED = {"read": 4}
        def select(key, row):
            return _RATES.get(key), _RATES.get("read"), RANK_2.get("read", 1), row.get(key)
        def shadow(_RATES):
            return _RATES.get("read")
        def local():
            RANK_2 = Frozen({"write": 2})
            return RANK_2.get("write")
        UNDECLARED.get("read")
        self._RATES.get("read")
        [_RATES.get("read") for _RATES in rows]
    """)
    assert [site.qualname for site in sites] == ["shadow", "local", "<module>", "<module>", "<module>"]
    assert {site.rule for site in sites} == {"STRING_DICT_GET"}


@pytest.mark.parametrize("codec", ["schema/json_wire.py", "schema/json_codec.py", "ir/bindings.py"])
def test_codec_allowlist_is_exact(codec: str) -> None:
    source = 'row.get("token") or 1 if isinstance(row, dict) else 0'
    assert not _sites(source, f"{gate.SIM_PATH}/{codec}")
    assert len(_sites(source, f"{gate.SIM_PATH}/prediction/{codec}")) == 2
    with pytest.raises(SyntaxError):
        _sites("broken(", f"{gate.SIM_PATH}/{codec}")


def _write(root: Path, path: str, source: str) -> None:
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(source, encoding="utf-8")


def _snapshot(root: Path) -> str:
    gate.git(root, "add", "--", _PATH)
    tree_id = gate.git(root, "write-tree").decode().strip()
    return gate.git(
        root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com",
        "commit-tree", tree_id, "-m", "Probe fixture",
    ).decode().strip()


def test_git_ratchet_does_not_trade_probes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    gate.git(tmp_path, "init", "--quiet")
    _write(tmp_path, _PATH, 'row.get("a")\nrow.get("b")\n')
    base = _snapshot(tmp_path)
    args = [_MODE, "--repo", str(tmp_path), "--base", base, "--json"]
    _write(tmp_path, _PATH, "\nrow.get( 'a' )\n")
    assert gate.main(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        "status": "PASS", "files_scanned": 1, "findings": [], "errors": [],
    }
    _write(tmp_path, _PATH, 'row.get("a")\nrow.get("a")\n')
    target = _snapshot(tmp_path)
    _write(tmp_path, _PATH, 'row.get("a") or 0\n')
    _write(tmp_path, f"{gate.SIM_PATH}/untracked.py", 'row.get("c")')
    assert gate.main(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["files_scanned"] == 2
    assert [item["rule"] for item in result["findings"]] == ["STRING_DICT_OR", "STRING_DICT_GET"]
    assert gate.main([*args, "--target", target]) == 1
    result = json.loads(capsys.readouterr().out)
    assert [item["line"] for item in result["findings"]] == [2]
    assert result["findings"][0]["expression"] == "row.get('a')"


def test_standalone_scan_needs_no_baseline_and_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    args = [_MODE, "--repo", str(tmp_path), "--json"]
    _write(tmp_path, _PATH, 'cfg.get("tp") or 1')
    assert gate.main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "FAIL"
    assert report["findings"][0]["rule"] == "STRING_DICT_OR"
    _write(tmp_path, _PATH, "broken(")
    assert gate.main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["errors"] and not report["findings"]
    with pytest.raises(SystemExit, match="2"):
        gate.main([*args, "--verify"])


def test_prediction_auxiliary_modules_have_no_probes() -> None:
    """Keep the cleaned modules at zero, including future files in both packages."""
    root = gate.ROOT / gate.SIM_PATH / "prediction"
    sources = [root / path for path in ("graph_analysis.py", "native_binding.py", "execution/layer_runs.py")]
    for package in ("capacity", "network"):
        folder = root / package
        assert (folder / "__init__.py").is_file()
        sources.extend(sorted(path for path in folder.rglob("*") if path.suffix in {".py", ".pyi"}))
    findings = [
        site for source in sources
        for site in gate.string_dict_sites(source.relative_to(gate.ROOT).as_posix(), source.read_text(encoding="utf-8"))
    ]
    assert findings == []
