# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 1 checks of the catalog-backed metamorphic and conservation laws."""

from itertools import islice
from pathlib import Path

import pytest
from scripts.ci.fuzz_sim_conservation import ANCHORS, MODELS, SEED, SKUS, Config, assess, candidates

pytestmark = pytest.mark.tier1

def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    # Register the fixed filename with the active perf reporter before fixture setup.
    plugin_path = Path(__file__).resolve().with_name("conftest.py")
    perf = metafunc.config.pluginmanager.get_plugin(str(plugin_path))
    perf.SUBSYSTEMS.setdefault("METAMORPHIC", perf.SUBSYSTEMS["L3"])


@pytest.mark.parametrize(
    ("index", "export", "laws"),
    (
        pytest.param(0, True, {"1", "2", "3", "4", "5"}, id="a2-dense-decode-dp2"),
        pytest.param(1, False, {"1", "2", "4", "5"}, id="a3-dense-prefill-dp4"),
        pytest.param(2, False, {"1", "2", "4", "5"}, id="a5-mxfp8-dense-dp8"),
        pytest.param(3, False, {"1", "2", "5"}, id="a2-int4-moe-sp"),
        pytest.param(4, True, {"1", "2", "3", "5"}, id="a3-mla-c8"),
        pytest.param(5, False, {"1", "2", "5"}, id="a3-dsa-dcp"),
        pytest.param(6, True, {"1", "2", "3", "5"}, id="a5-gdn-mxfp4-spec-3-to-2"),
        pytest.param(7, False, {"1", "2", "5"}, id="a5-dspark-mxfp8-spec-7-to-4"),
        pytest.param(8, True, {"1", "2", "3"}, id="a5-kda-mla"),
        pytest.param(9, False, {"1", "2", "5"}, id="a2-prefill-pp-pcp"),
    ),
)
def test_catalog_receipt_laws(index: int, export: bool, laws: set[str], tmp_path) -> None:
    config = ANCHORS[index]
    result = assess(config, export=export, out=tmp_path)
    assert not result.rejection, (config, result.rejection)
    assert not result.violations, "\n".join([
        str(config), *(f"Law {v.law_id} [{v.root_signature}] {v.detail}" for v in result.violations),
    ])
    assert set(result.checked) == laws


def test_sampler_catalog_and_topology_coverage() -> None:
    size = len(ANCHORS) + len(MODELS) + len(SKUS)
    first = tuple(islice(candidates(SEED), size))
    assert first == tuple(islice(candidates(SEED), size))
    assert len(set(first)) == size
    assert {c.model for c in first} == set(MODELS)
    assert len(MODELS) == 46
    assert {c.sku for c in first} == set(SKUS)
    assert {c.spec_label for c in first} == {"none", "3->2", "7->4"}
    assert {c.dp for c in first if c.is_dp_check} == {2, 4, 8}


@pytest.mark.parametrize("degree", (2, 4, 8))
def test_global_batch_declares_equal_replica_partitions(degree: int) -> None:
    config = Config("qwen3-32b", "Ascend910B4-1", batch=degree * 3, dp=degree)
    case, request = config.compose()
    assert case.runtime.parallel.dp == degree
    assert case.runtime.parallel.tp == 1
    assert request.sequences == (3,) * degree
    assert sum(request.sequences) == config.batch
