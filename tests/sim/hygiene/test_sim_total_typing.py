# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the TT02 checks for primitive Slot aliases and NewType bases."""

from pathlib import Path
from textwrap import dedent

import pytest
from scripts.ci import check_sim_total_typing as gate


def scan(tmp_path: Path, **modules: str) -> set[tuple[str, str]]:
    sim = tmp_path / gate.SIM_PATH
    sim.mkdir(parents=True)
    for name, source in modules.items():
        (sim / f"{name}.py").write_text(dedent(source), encoding="utf-8")
    return {(item.qualname, item.rule) for item in gate.scan_tree(tmp_path, baseline_paths=set()).findings}


@pytest.mark.parametrize("declaration", ['MyAlias: TypeAlias = "Value[int]"', 'MyAlias = "Value[int]"'])
def test_quoted_slot_alias(tmp_path: Path, declaration: str) -> None:
    assert scan(
        tmp_path,
        example=f"""\
            from typing import TypeAlias
            from .ir.total_values import Slot as Value

            {declaration}
            """,
    ) == {("MyAlias", "TT02_SLOT_PRIMITIVE")}


@pytest.mark.parametrize("body", ['"Value[Scalar]"', "Value[Scalar]"])
def test_imported_slot_alias(tmp_path: Path, body: str) -> None:
    findings = scan(
        tmp_path,
        provider=f"""\
            from typing import TypeAlias
            from .ir.total_values import Slot as Value

            Scalar = int
            RemoteAlias: TypeAlias = {body}
            """,
        reexport="from .provider import RemoteAlias as Exported",
        consumer="""\
            from typing import TypeAlias
            from .reexport import Exported

            LocalAlias: TypeAlias = Exported
            """,
    )
    assert findings == {
        ("RemoteAlias", "TT02_SLOT_PRIMITIVE"),
        ("LocalAlias", "TT02_SLOT_PRIMITIVE"),
    }


def test_newtype_rejects_primitive_slot_bases(tmp_path: Path) -> None:
    findings = scan(
        tmp_path,
        provider="""\
            from typing import TypeAlias, TypeVar
            from .ir.total_values import Slot as Value

            T = TypeVar("T")
            SlotOf: TypeAlias = "Value[T]"
            IntSlot = "SlotOf[int]"
            """,
        consumer="""\
            from typing import NewType as Nominal, TypeAlias, TypeVar
            from .ir.total_values import Slot
            from .provider import IntSlot

            Direct = Nominal("Direct", Slot[float])
            Indirect = Nominal("Indirect", IntSlot)
            Keyword = Nominal(name="Keyword", tp=Slot[bytes])
            Allowed = Nominal("Allowed", int)
            T = TypeVar("T")
            Maybe: TypeAlias = "T | None"
            UnionSlot: TypeAlias = Slot[int | float]
            direct_annotation: Slot[int]
            label: str = "Slot[int]"
            """,
    )
    assert findings == {
        ("IntSlot", "TT02_SLOT_PRIMITIVE"),
        ("Direct", "TT02_SLOT_PRIMITIVE"),
        ("Indirect", "TT02_SLOT_PRIMITIVE"),
        ("Keyword", "TT02_SLOT_PRIMITIVE"),
    }
