# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import json
import shlex

from mindie_agent.sim.stacks.vllm_ascend.launch_codec import VllmAscendLaunchCodec


def test_recorded_launcher_emits_native_speculation_compilation_and_checkpoint_guard():
    codec = VllmAscendLaunchCodec()
    compilation = {
        "mode": 3, "custom_ops": ["+rms_norm"], "capture_sizes": [3, 6],
        "pass_config": {"fuse_norm_quant": True, "enable_noop": True},
        "unregistered": True,
    }
    (ingress,) = codec.decode_launch_config(
        f"vllm serve Qwen/Qwen3-8B --spec-method deepseek_mtp "
        f"--speculative-config.num_speculative_tokens=2 --compilation-config {shlex.quote(json.dumps(compilation))}",
    )
    script, ledger = codec.render_recorded_launch(ingress, replace_checkpoint=True)
    assert ': "${MODEL_DIR:?}"' in script
    assert "--spec-method" not in script
    assert "--speculative-config '{" in script
    arguments = shlex.split(script.replace(chr(92) + "\n", ""))
    assert json.loads(arguments[arguments.index("--speculative-config") + 1]) == {
        "method": "mtp", "num_speculative_tokens": 2,
    }
    assert json.loads(arguments[arguments.index("--compilation-config") + 1]) == {
        "mode": 3, "custom_ops": ["+rms_norm"], "cudagraph_capture_sizes": [3, 6],
        "pass_config": {"enable_noop": True},
    }
    assert next(row for row in ledger if row["flag"] == "--spec-method")["disposition"] == "changed"
