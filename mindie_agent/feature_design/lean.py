# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Small, closed Lean source vocabulary shared by the proof exporters."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .domain import mapping
from .graph import Record


def _nat(x: object) -> int:
    if type(x) is not int or x < 0:
        raise ValueError(f"not a natural number: {x!r}")
    return x


def _bool(x: object) -> str:
    if type(x) is not bool:
        raise ValueError("expected a Boolean")
    return "true" if x else "false"


def _record(x: object) -> Record:
    return mapping(x, "certificate record")


def _list(x: object) -> list[object]:
    if not isinstance(x, list):
        raise ValueError("expected an array in the certificate")
    return x


def _rows(x: object) -> list[Record]:
    return [_record(r) for r in _list(x)]


def _vec(xs: Iterable[str]) -> str:
    return "[" + ",".join(xs) + "]"


def _nums(xs: object) -> str:
    return _vec(str(_nat(i)) for i in _list(xs))


def _tuple(xs: Iterable[object]) -> str:
    return "⟨" + ",".join(str(_nat(x)) for x in xs) + "⟩"


def _fields(row: Record, names: Iterable[str]) -> str:
    return ",".join(str(_nat(row[k])) for k in names)


def _source(module: str = "Checker") -> str:
    pkg = Path(__file__).resolve().parent
    installed = pkg / "_data" / f"{module}.lean"
    path = (
        installed
        if installed.is_file()
        else pkg.parents[1] / "formal" / "FeatureDesign" / f"{module}.lean"
    )
    return path.read_text(encoding="utf-8")


class Writer:
    def __init__(self, prefix: str = "verified") -> None:
        self.prefix = prefix
        self.lines: list[str] = []
        self.checks: list[str] = []
        self.axioms = 0

    def define(self, name: str, kind: str, value: str) -> None:
        self.lines.append(f"def {name} : {kind} := {value}")

    def check(self, expr: str) -> None:
        self.checks.append(expr)
        if len(self.checks) == 24:
            self.flush()

    def flush(self) -> None:
        if self.checks:
            name = f"{self.prefix}{self.axioms}"
            tests = _vec(self.checks)
            self.lines.append(f"theorem {name} : ({tests} : List Bool).all id = true := by decide")
            self.lines.append(f"#print axioms {name}")
            self.axioms += 1
            self.checks.clear()
