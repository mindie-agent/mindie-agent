# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared generators and evidence helpers for the R3 property guards."""

from hashlib import sha256
from pathlib import Path

from tests.property._pbt import for_all
from tests.sim.reconciliation.test_four_layer_ruler import inputs as inputs

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "mindie_agent" / "sim" / "_data"


def property_examples(predicate, *, lower=1, upper=100, name):
    try:
        from hypothesis import given, settings, strategies
    except ModuleNotFoundError as exc:
        if exc.name != "hypothesis":
            raise
        for_all(lambda rng: rng.randint(lower, upper), predicate, name=name)
    else:
        @settings(derandomize=True, max_examples=50, deadline=None, database=None)
        @given(strategies.integers(min_value=lower, max_value=upper))
        def run(value):
            predicate(value)

        run()


def tree_digest(root):
    return {path.relative_to(root): sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}
