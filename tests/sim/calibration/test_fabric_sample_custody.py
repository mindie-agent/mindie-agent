# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import pytest
from mindie_agent.sim.calibration.primitive_fitter import (
    FitCapture,
    FitEnvironment,
    _fabric_sample,
    fit_primitives,
)
from mindie_agent.sim.primitives.sealer import load_sku_hardware_spec

pytestmark = pytest.mark.tier0


def test_missing_fabric_qualification_fails_custody_gate():
    sample = _fabric_sample({
        "tier": "d2d_intra_node",
        "collective": "allgather",
        "wire_bytes": 65536,
        "duration_us": 12.0,
    })
    assert sample.qualified is False

    sku = "Ascend910_9382"
    clock_mhz = load_sku_hardware_spec(sku)["nominal_clock_mhz"]
    env = FitEnvironment(sku, "9.3", "26.2.rc1", "test-env", clock_mhz)
    capture = FitCapture(env, f"capture://fit/fabric/{'a' * 64}", fabric=(sample,))
    with pytest.raises(ValueError, match="^primitive_fit_fabric_unqualified$"):
        fit_primitives((capture,))
