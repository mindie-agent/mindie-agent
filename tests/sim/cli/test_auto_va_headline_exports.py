# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the eight AutoVA headline exports through the CLI."""

import json

import pytest
from mindie_agent.cli import main


# These full-model exports run canonical replay and capacity reporting on CPU.
@pytest.mark.case_timeout(150)
@pytest.mark.parametrize(("model", "hardware", "tp", "ep"), [
    ("qwen3-32b", "a2", 4, None),
    ("qwen3-32b", "a3", 4, None),
    ("qwen3-32b", "a5", 4, None),
    ("kimi-k3.1", "a5", 8, 8),
    ("deepseek-v3.2", "a5", 8, 8),
    ("deepseek-v3", "a3", 8, 8),
    ("deepseek-v3", "a5", 8, 8),
    ("qwen3.5-35b-a3b", "a5", 4, 4),
])
def test_auto_va_headline_export(capsys, model, hardware, tp, ep):
    args = [
        "sim", "export", "--model", model, "--hardware", hardware,
        "--admission-mode", "uncertified_structural_probe", "--weight-quant", "auto_va", "--stdout-only", "--json",
        "--tp", str(tp), "--dp", "1",
    ]
    if ep is not None:
        args.extend(("--ep", str(ep)))

    rc = main(args)
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    if (model, hardware, tp, ep) == ("kimi-k3.1", "a5", 8, 8):
        assert rc == 3, captured.out + captured.err
        assert result["error_code"] == "SIM_INFEASIBLE_HBM_OOM"
        assert result["payload"]["domain_outcome"] == "infeasible"
        return
    assert rc == 0, captured.out + captured.err
    assert result["schema"] == "mindie.result/1"
    assert result["exit_code"] == 0
    assert result["outcome"] == "succeeded"
    assert result["is_error"] is False
    assert result["payload"]["command"] == "export"
    assert result["payload"]["model_name"] == model
    assert result["payload"]["domain_outcome"] == "ok"
