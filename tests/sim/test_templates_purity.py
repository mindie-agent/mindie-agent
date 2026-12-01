# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Import boundaries for prediction compatibility exports and CATLASS packing."""

import sys

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.prediction.runtime import wave_pack
from mindie_agent.sim.templates import _catlass_periodic

pytestmark = pytest.mark.tier0


def test_prediction_package_defers_legacy_implementation_imports():
    outcome = run_owned(ProcessSpec(
        argv=(sys.executable, "-c", """
import sys
from mindie_agent.sim.prediction.runtime.credit_transfer import FiniteTransfer
assert 'mindie_agent.sim.prediction.api' not in sys.modules
assert 'mindie_agent.sim.prediction.graph_analysis' not in sys.modules
assert 'mindie_agent.sim.prediction.program.primitives' not in sys.modules
from mindie_agent.sim.prediction.collectives.transfer import FiniteTransfer as collective_transfer
assert collective_transfer is FiniteTransfer
from mindie_agent.sim.prediction import predict
from mindie_agent.sim.prediction.api import predict as implementation
assert predict is implementation
"""),
        deadline=Deadline.from_timeout(15),
    ))
    assert outcome.exit_code == 0, outcome.stderr.decode()


def test_catlass_reuses_runtime_wave_packing():
    assert _catlass_periodic._pack_wave_stage_tuple is wave_pack._pack_wave_stage_tuple
    assert _catlass_periodic._build_packed_wave_plan_struct is wave_pack._build_packed_wave_plan_struct
