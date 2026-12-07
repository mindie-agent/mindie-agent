# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import sys
from hashlib import sha256
from pathlib import Path

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.prediction.operators.moe_transport.leaf import project_native_dispatch_ports
from mindie_agent.sim.prediction.runtime import accel_cache
from mindie_agent.sim.schema.abi import validate_soc_arch
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.scenario import resolve_layer_geometry
from scripts.ci.check_sim_total_typing import scan_tree

ROOT = Path(__file__).resolve().parents[3]
DENSE_LEAF = "mindie_agent/sim/prediction/operators/matrix/dense_leaf.py"
# Content at the start of the sweep. The dense operator is verify-only.
DENSE_LEAF_SHA256 = "fc24dd7f08e0f107eda9b692a5ca323ed02a93886c2352f7f7ad8344cd801b02"


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("platform_name", "os_name", "extension"),
    [("darwin", "posix", ".dylib"), ("linux", "posix", ".so"), ("win32", "nt", ".dll")],
)
def test_accel_cache_library_extension(platform_name: str, os_name: str, extension: str) -> None:
    assert accel_cache._library_extension_for(platform_name, os_name) == extension


@pytest.mark.tier0
def test_dispatch_ports_use_the_schema_arch_validator() -> None:
    model = load_model("kimi-k3.1")
    layer = next(layer for layer in model.layer_plans if layer.ffn == "moe")
    geom = resolve_layer_geometry(model, ParallelSpec(), layer.index)
    shape = (2, geom.hidden_size)
    op = OpSpec(
        op_id="dispatch", family="moe_dispatch", phase="decode", stage=0, layer=0,
        requests=(), dtype="bf16", semantic_shape=shape, local_shape=shape,
        padded_shape=shape, launch_shape=shape,
    )
    baseline = project_native_dispatch_ports(op, geom=geom, world_size=2, soc_arch="A5")
    assert baseline[0][0].shape == shape
    assert project_native_dispatch_ports(op, geom=geom, world_size=2, soc_arch="example-arch") == baseline
    code = "dispatch_ports_soc_arch_invalid"
    with pytest.raises(ModelingError, match=f"^{code}:") as schema_error:
        validate_soc_arch("invalid arch", code)
    with pytest.raises(ModelingError, match=f"^{code}:") as dispatch_error:
        project_native_dispatch_ports(op, geom=geom, world_size=2, soc_arch="invalid arch")
    assert str(dispatch_error.value) == str(schema_error.value)
    assert isinstance(dispatch_error.value.__cause__, ModelingError)
    assert str(dispatch_error.value.__cause__) == str(schema_error.value.__cause__)


@pytest.mark.case_timeout(90)
def test_dense_leaf_is_unchanged_and_has_no_ast_typing_debt() -> None:
    assert sha256((ROOT / DENSE_LEAF).read_bytes()).hexdigest() == DENSE_LEAF_SHA256
    scan = scan_tree(ROOT)
    assert DENSE_LEAF in scan.files
    assert [finding for finding in scan.findings if finding.path == DENSE_LEAF] == []


def test_core_consumers_import_in_a_fresh_interpreter() -> None:
    modules = (
        "mindie_agent.contracts.vocabulary",
        "mindie_agent.core.cli_kit",
        "mindie_agent.core.platform",
        "mindie_agent.core.process",
        "mindie_agent.sim.cli.delegated_schema",
        "mindie_agent.sim.cli.matrix",
        "mindie_agent.sim.prediction.network.unmodeled_gate",
        "mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch",
        "mindie_agent.sim.sweep.mapreduce",
    )
    script = "from importlib import import_module\n" + "\n".join(
        f"import_module({module!r})" for module in modules
    )
    result = run_owned(ProcessSpec(
        (sys.executable, "-c", script), Deadline.from_timeout(15), cwd=ROOT,
        env_overrides=(("PYTHONDONTWRITEBYTECODE", "1"),),
    ))
    assert result.exit_code == 0, result.stderr.decode()
