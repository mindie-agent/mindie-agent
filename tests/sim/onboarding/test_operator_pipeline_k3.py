# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from pathlib import Path

import pytest
from mindie_agent.sim.onboarding.operator_pipeline import _verify_sim_owner
from mindie_agent.sim.templates import dsl_catalog

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("template_id", dsl_catalog.DSL_KERNEL_IDS)
def test_builtin_k3_owner_verifies_reference_enumeration(template_id):
    target = Path(dsl_catalog.__file__).resolve()

    ok, details, violations = _verify_sim_owner(False, target, "", template_id, None, None, {})

    assert ok is True
    assert details == {
        "owner": "builtin_template_catalog",
        "checked": True,
        "matched": True,
        "tier": "K3",
        "template_id": template_id,
        "lowered": False,
        "verification": "reference_enumeration_only",
    }
    assert violations == []
