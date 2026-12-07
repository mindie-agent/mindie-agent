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
from mindie_agent.sim.stacks.vllm_ascend.launch_codec import VllmAscendLaunchCodec
from mindie_agent.sim.stacks.vllm_ascend.wire import normalize_runtime_wire


@pytest.mark.parametrize(("method", "family"), [
    ("future_arch_mtp", "mtp"),
    ("dflash_2", "dflash2"),
    ("ngram_gpu", "ngram"),
])
def test_launch_and_runtime_wire_normalize_speculative_family(method, family):
    codec = VllmAscendLaunchCodec()
    (launch,) = codec.decode_launch_config(
        f"vllm serve Qwen/Qwen3-8B --speculative-config.method={method} "
        "--speculative-config.num_speculative_tokens=1",
    )
    assert dict(launch.raw_stack_flags)["requested_spec_method"] == family
    assert normalize_runtime_wire({
        "metadata": {"spec_method": method},
        "speculative_config": {"method": method, "num_speculative_tokens": 1},
    }) == {
        "metadata": {"spec_method": family},
        "speculative_config": {"method": family, "num_speculative_tokens": 1},
    }
