# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CANN 9.3 standby layout, probe diagnostics, and readiness regressions."""

import contextlib
import io
import json
import os
import sys
import time
import unittest
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.capture import cann_abi, native_capture
from mindie_agent.profiler.capture.cann_abi import ProfilerUsageError
from mindie_agent.profiler.cli import capture as capture_cli
from test_cann9_native_capture import (
    _ACL_EXPORTS,
    _MSPTI_EXPORTS,
    _cpu_capture_lease,
    _elf_exports,
    _write_capture_headers,
    _write_tool,
)


@unittest.skipUnless(sys.platform == "linux", "native capture requires Linux")
class TestCann93Standby(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def _toolkit(self, tmp_path, monkeypatch):
        self.tmp = tmp_path
        self.env = monkeypatch
        self.root = self.tmp / "cann"
        self.arch = self.root / "aarch64-linux"
        self.arch.mkdir(parents=True)
        self.info = self.arch / "ascend_toolkit_install.info"
        self.info.write_text("version=9.3.0\narch=aarch64\n", encoding="utf-8")
        self.mspti = self.arch / "tools" / "mspti"
        _write_capture_headers(self.root / "include", self.mspti / "include")
        self.install = cann_abi.discover_cann9(self.root)
        _elf_exports(self.tmp, self.install.libascendcl_so, _ACL_EXPORTS)
        _elf_exports(self.tmp, self.mspti / "lib64" / "libmspti.so", _MSPTI_EXPORTS)
        self.install = cann_abi.discover_cann9(self.root)

    def prepare(self, **kwargs):
        return native_capture.prepare_standby_session(
            "slow_model", output_dir=self.tmp / "out", cann_root=self.root, shm_dir=self.tmp, **kwargs,
        )

    def test_standby_accepts_layout_and_slow_probe_and_injects_pythonpath(self):
        python_dirs = [
            self.root / "python" / "site-packages",
            self.arch / "python" / "site-packages",
            self.root / "latest" / "python" / "site-packages",
            self.arch / "fwkplugin" / "python" / "site-packages",
        ]
        for directory in python_dirs:
            directory.mkdir(parents=True)
        install = cann_abi.discover_cann9(self.root)
        self.assertEqual(install.acl_include_dir, self.root / "include")
        self.assertEqual(install.mspti_include_dir, self.mspti / "include")
        self.assertEqual(install.libmspti_so, self.mspti / "lib64" / "libmspti.so")

        marker = self.tmp / "abi-probed"
        _elf_exports(
            self.tmp, install.libmspti_so, _MSPTI_EXPORTS,
            constructor=f"""
#include <stdio.h>
#include <unistd.h>
__attribute__((constructor)) static void load(void) {{
    usleep(250000);
    FILE *marker = fopen({json.dumps(str(marker))}, "w");
    if (marker) {{ fputs("loaded", marker); fclose(marker); }}
}}
""",
        )
        self.env.setenv("PYTHONPATH", str(self.tmp / "existing"))
        started = time.monotonic()
        receipt = self.prepare(extra_env={"PYTHONPATH": str(self.tmp / "server_env")})
        self.assertGreaterEqual(time.monotonic() - started, 0.25)
        self.assertEqual(marker.read_text(), "loaded")
        self.assertGreater(Path(receipt["shim_so"]).stat().st_size, 0)
        self.assertEqual(receipt["status"], "standby_ready")
        self.assertTrue(Path(receipt["shm_path"]).is_file())
        self.assertEqual(
            receipt["inject_env"]["PYTHONPATH"].split(os.pathsep),
            [str(path) for path in (*python_dirs, self.tmp / "server_env")],
        )
        self.assertIn(str(install.libmspti_so.parent), receipt["inject_env"]["LD_LIBRARY_PATH"].split(os.pathsep))

    def test_missing_paths_reach_standby_error(self):
        missing = self.root / "include" / "acl" / "acl_rt.h"
        missing.unlink()
        cap = cann_abi.capability_matrix(cann_abi.discover_cann9(self.root))
        self.assertEqual(cap["missing_paths"], [str(missing)])
        self.assertIsNone(cap["probe_exit_code"])
        with self.assertRaises(ProfilerUsageError) as error:
            self.prepare()
        self.assertIn("probe_reason=missing ABI paths", str(error.exception))
        self.assertIn(f"missing_paths={[str(missing)]}", str(error.exception))
        self.assertIn("gear=fast, version=9.3.0", str(error.exception))

    def test_probe_failure_and_timeout_reach_standby_error(self):
        _elf_exports(self.tmp, self.install.libmspti_so, _MSPTI_EXPORTS[:-1])
        with self.assertRaises(ProfilerUsageError) as error:
            self.prepare()
        message = str(error.exception)
        self.assertIn("probe_reason=ABI probe failed", message)
        self.assertIn("probe_timed_out=False", message)
        self.assertIn("probe_exit_code=1", message)
        self.assertIn("undefined symbol: msptiGetTimestamp", message)

        # A loader constructor stalls the actual ctypes child past its deadline.
        _elf_exports(
            self.tmp, self.install.libmspti_so, _MSPTI_EXPORTS,
            constructor=r"""
#include <stdio.h>
#include <unistd.h>
__attribute__((constructor)) static void load(void) {
    fputs("libmspti.so: loader entered\n", stderr);
    sleep(30);
}
""",
        )
        cap = cann_abi.capability_matrix(self.install, probe_timeout_s=0.2)
        assert cap["probe_timed_out"] is True
        assert cap["probe_reason"] == "ABI probe timed out after 0.2s"
        with self.assertRaises(ProfilerUsageError) as error:
            self.prepare()
        message = str(error.exception)
        self.assertIn("probe_reason=ABI probe timed out after 10s", message)
        self.assertIn("probe_timed_out=True", message)
        self.assertIn("probe_exit_code=-15", message)
        self.assertIn("probe_stderr=libmspti.so: loader entered", message)

        # The child interpreter can no longer exec its own entry point.
        interpreter = self.tmp / "python"
        interpreter.symlink_to(sys.executable)
        outcome = run_owned(ProcessSpec(
            argv=(str(interpreter), "-c", """
import sys
from pathlib import Path
from mindie_agent.profiler.capture.native_capture import prepare_standby_session
interpreter = Path(sys.argv[3])
assert Path(sys.executable) == interpreter
interpreter.unlink()
prepare_standby_session("bad_exec", cann_root=sys.argv[1], output_dir=sys.argv[2])
""", str(self.root), str(self.tmp / "out"), str(interpreter)),
            deadline=Deadline.from_timeout(5),
        ))
        self.assertEqual(outcome.exit_code, 1)
        message = outcome.stderr.decode()
        self.assertIn("probe_reason=ABI probe failed", message)
        self.assertIn("probe_timed_out=False", message)
        self.assertIn("probe_exit_code=None", message)
        self.assertIn("probe_stderr=FileNotFoundError: [Errno 2]", message)
        self.assertIn(str(interpreter), message)
        self.assertFalse((self.tmp / "out").exists())

    def test_older_installations_preserve_standby_prefix_and_disable_cann8_fallback(self):
        for version in ("8.2.0", "9.1.0"):
            with self.subTest(version=version):
                self.info.write_text(f"version={version}\n", encoding="utf-8")
                with self.assertRaisesRegex(
                    ProfilerUsageError, r"^standby sessions require the CANN 9\.2\+ native capture ABI",
                ):
                    self.prepare()
        self.info.write_text("version=8.2.0\n", encoding="utf-8")
        install = cann_abi.discover_cann9(self.root)
        install.msprof_bin.parent.mkdir(parents=True, exist_ok=True)
        install.msprof_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        install.msprof_bin.chmod(0o755)
        self.assertEqual(
            cann_abi.capability_matrix(install, allow_host_msprof=False)["msprof"],
            str(install.msprof_bin.resolve()),
        )
        install.msprof_bin.unlink()
        msprof = _write_tool(self.tmp / "bin" / "msprof", "import sys\nsys.exit(0)\n")
        self.env.setenv("PATH", str(msprof.parent), prepend=os.pathsep)
        self.assertIsNone(cann_abi.capability_matrix(install, allow_host_msprof=False)["msprof"])
        self.assertEqual(cann_abi.capability_matrix(install)["msprof"], str(msprof))

    @pytest.mark.case_timeout(90)
    def test_startup_wait_cli_budget_and_attach_exceed_sixty_seconds(self):
        opts = [
            "--attach", "slow_model", "--startup-wait-s", "300", "--capture-timeout-s", "20",
            "--cleanup-grace-s", "1",
        ]
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(capture_cli.main([*opts, "--dry-run", "--outer-timeout-s", "321"]), 0)
        self.assertEqual(json.loads(stdout.getvalue())["timeouts"]["warmup_timeout_s"], 300)
        with self.assertRaisesRegex(ProfilerUsageError, "321.0s"):
            capture_cli.main([*opts, "--dry-run", "--outer-timeout-s", "320"])

        self.prepare()
        lease_path = self.tmp / "lease.json"
        lease_path.write_text(json.dumps(_cpu_capture_lease(self.tmp, self.env)), encoding="utf-8")
        report_path = self.tmp / "report.json"
        # Exercise the >60-second runtime boundary within the farm's case cap.
        started = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            assert capture_cli.main([
                "--attach", "slow_model", "--startup-wait-s", "61", "--capture-timeout-s", "20",
                "--cleanup-grace-s", "1", "--outer-timeout-s", "82", "--cann-root", str(self.root),
                "--shm-dir", str(self.tmp), "--output-dir", str(self.tmp / "out"),
                "--output", str(report_path), "--lease-file", str(lease_path),
            ]) == 1
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIn("warmup_timeout_exceeded:61.0s", report["notes"])
        self.assertEqual(report["failure_class"], "no_steps_detected")
        self.assertGreaterEqual(time.monotonic() - started, 61.0)

    def test_partial_arch_acl_falls_back_to_complete_root_acl_headers(self):
        partial_arch_acl = self.arch / "include" / "acl" / "acl_rt.h"
        partial_arch_acl.parent.mkdir(parents=True, exist_ok=True)
        partial_arch_acl.touch()
        install = cann_abi.discover_cann9(self.root)
        self.assertEqual(install.acl_include_dir, self.root / "include")
        cap = cann_abi.capability_matrix(install)
        self.assertTrue(cap["native_shim"])
        self.assertEqual(cap["missing_paths"], [])
