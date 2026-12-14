# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import replace

import pytest
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.workload import (
    RequestView,
    SpeculativeWorkloadPolicy,
    commit_tokens_for_view,
)


def test_pre_expansion_speculative_commit_uses_verified_window():
    view = RequestView.create(
        "analysis0", 1, 128, True, "decode",
        draft_proposal_tokens=1, draft_advanced_tokens=2,
    )
    assert commit_tokens_for_view(view) == 2
    with pytest.raises(ModelingError, match="^recover_ssm_commit_advancement_out_of_range:analysis0:3:2$"):
        commit_tokens_for_view(replace(view, draft_advanced_tokens=3))


def test_speculative_method_at_case_ingress():
    policy = SpeculativeWorkloadPolicy.create("future_arch_mtp", 1)
    runtime = Software.from_mapping({"speculative_input": {"spec_method": "qwen3_5_mtp"}})
    assert policy.to_dict()["spec_method"] == "mtp"
    assert runtime.speculative_input.spec_method == "mtp"
