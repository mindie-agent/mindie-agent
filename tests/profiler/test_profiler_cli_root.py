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
import sys
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.__main__ import SUBCOMMANDS, main


def test_root_help_lists_all_commands(capsys):
    expected = {
        "inventory", "analyze", "correlate", "compare", "reconcile", "comm", "advisor", "sql",
        "kernels", "op-pipe", "export-sim-case", "export-raw", "capture", "build-shim", "inspect-op",
        "inspect-op-abi", "fabric-probe", "aclgraph", "version", "doctor", "bench",
    }
    assert set(SUBCOMMANDS) == expected
    assert len(SUBCOMMANDS) == len(expected)
    for flag in ("-h", "--help"):
        assert main([flag]) == 0
        assert set(SUBCOMMANDS) <= set(capsys.readouterr().out.split())
    assert main(["--schema"]) == 0
    assert json.loads(capsys.readouterr().out)["subcommands"] == list(SUBCOMMANDS)


def test_unknown_command_exits_2_with_choices(capsys):
    assert main(["bogus"]) == 2
    err = capsys.readouterr().err
    assert "bogus" in err
    for name in SUBCOMMANDS:
        assert name in err


def test_option_first_dispatches_to_analyze(tmp_path, capsys):
    capture = tmp_path / "kernel_details.csv"
    capture.write_text(
        "Name,Type,Start Time(us),Duration(us),Accelerator Core\n"
        "matmul,MatMul,1,2,AI_CORE\n", encoding="utf-8",
    )
    assert main(["--root", str(tmp_path), "--source", "csv", "--full-range", "--full-report"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["schema_version"] == "mindie-profile-summary/1"
    assert result["top_hotspot_kernels"][0]["name"] == "matmul"


@pytest.mark.parametrize("command", SUBCOMMANDS)
def test_subcommand_help_still_routes(command, capsys):
    try:
        assert main([command, "--help"]) == 0
    except SystemExit as exc:
        assert exc.code == 0
    captured = capsys.readouterr()
    assert "usage:" in captured.out
    assert captured.err == ""
    if command == "analyze":
        assert "--root" in captured.out


def test_inspect_op_abi_and_aclgraph_cli_wiring(capsys, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["inspect-op-abi", "--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "inspect-op-abi" in help_out

    assert main(["inspect-op-abi", "--op", "aclnnPagedAttention", "--cann-version", "8.0"]) == 0
    abi_card = json.loads(capsys.readouterr().out)
    assert abi_card["card"]["api"] == "aclnnPagedAttention"
    assert abi_card["identity"]["version_supported"] is True
    assert abi_card["identity"]["requested_version"] == "8.0"

    assert main(["aclgraph", "--tool", "aclgraph_launch_floor", "--args-json", "{}"]) == 2
    assert "retired" in capsys.readouterr().err

    assert main(["aclgraph", "launch-floor", "--mode", "full"]) == 0
    floor_out = capsys.readouterr().out.strip()
    assert len(floor_out.encode("utf-8")) <= 250
    floor_card = json.loads(floor_out)
    assert floor_card["ok"] == 1
    assert floor_card["r"] == "launch-floor"
    assert floor_card["mode"] == "full"


def test_version_consistency_matches_pyproject(capsys):
    import tomllib
    from pathlib import Path

    import mindie_agent.profiler as mindie_profiler

    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    )
    expected = mindie_profiler.__version__
    assert expected == "0.5.18"
    assert "mindie-profiler" not in pyproject["project"]["scripts"]
    assert pyproject["project"]["scripts"]["mindie"] == "mindie_agent.cli:main"
    assert "ijson>=3.4,<4" in pyproject["project"]["optional-dependencies"]["streaming"]

    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"MindIE Profiler {expected}"

    assert main(["version", "--json"]) == 0
    ver_payload = json.loads(capsys.readouterr().out)
    assert ver_payload["version"] == expected


def test_doctor_discovers_bundled_sim_without_importing_it():
    repo = str(Path(__file__).resolve().parents[2])
    code = (
        "import sys; "
        f"sys.path.insert(0, {repo!r}); "
        "from mindie_agent.profiler.cli.advisor import doctor_report; "
        "facts = doctor_report()['mindie_sim_bridge']; "
        "assert facts['installed'] and facts['structure_api_ready'] and facts['cohort_comparison_ready']; "
        "assert not any(name == 'mindie_agent.sim' or name.startswith('mindie_agent.sim.') for name in sys.modules)"
    )
    result = run_owned(ProcessSpec((sys.executable, "-I", "-c", code), Deadline.from_timeout(10)))
    assert result.exit_code == 0, result.stderr
