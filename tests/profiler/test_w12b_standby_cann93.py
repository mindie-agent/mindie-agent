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
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mindie_agent.core.process import OutcomeState, ProcessOutcome
from mindie_agent.profiler.capture import cann_abi, native_capture
from mindie_agent.profiler.capture.cann_abi import ProfilerUsageError
from mindie_agent.profiler.cli import capture as capture_cli


@unittest.skipUnless(sys.platform == "linux", "native capture requires Linux")
class TestCann93Standby(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.tmp / "cann"
        self.arch = self.root / "aarch64-linux"
        self.arch.mkdir(parents=True)
        self.info = self.arch / "ascend_toolkit_install.info"
        self.info.write_text("version=9.3.0\narch=aarch64\n", encoding="utf-8")
        self.mspti = self.arch / "tools" / "mspti"
        for path in (
            self.root / "include" / "acl" / "acl_rt.h",
            self.root / "include" / "acl" / "acl_prof.h",
            self.arch / "lib64" / "libascendcl.so",
            self.mspti / "include" / "mspti.h",
            self.mspti / "lib64" / "libmspti.so",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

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

        run_owned = cann_abi.run_owned

        def slow_probe(spec):
            self.assertEqual(spec.argv[6], str(install.libmspti_so))
            outcome = run_owned(replace(
                spec, argv=(sys.executable, "-I", "-S", "-c", "import time; time.sleep(0.25)"),
            ))
            self.assertGreater(outcome.elapsed_ms, 180)
            return outcome

        with (
            patch.object(cann_abi, "run_owned", side_effect=slow_probe),
            patch.object(native_capture, "ensure_capture_shim_binary", return_value=self.tmp / "shim.so"),
            patch.dict(os.environ, {"PYTHONPATH": str(self.tmp / "existing")}),
        ):
            receipt = self.prepare(extra_env={"PYTHONPATH": str(self.tmp / "server_env")})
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
        with patch.object(cann_abi, "run_owned") as probe:
            cap = cann_abi.capability_matrix(cann_abi.discover_cann9(self.root))
            self.assertEqual(cap["missing_paths"], [str(missing)])
            with self.assertRaises(ProfilerUsageError) as error:
                self.prepare()
        probe.assert_not_called()
        self.assertIn("probe_reason=missing ABI paths", str(error.exception))
        self.assertIn(f"missing_paths={[str(missing)]}", str(error.exception))
        self.assertIn("gear=fast, version=9.3.0", str(error.exception))

    def test_probe_failure_and_timeout_reach_standby_error(self):
        for timed_out, exit_code, reason in (
            (False, 1, "ABI probe failed"),
            (True, -15, "ABI probe timed out after 2.5s"),
        ):
            with self.subTest(reason=reason):
                outcome = ProcessOutcome(
                    OutcomeState.FAILED, exit_code, b"", b"libmspti.so: undefined symbol\n",
                    False, False, timed_out, False, 0.0,
                )
                with (
                    patch.object(cann_abi, "run_owned", return_value=outcome),
                    self.assertRaises(ProfilerUsageError) as error,
                ):
                    self.prepare()
                message = str(error.exception)
                self.assertIn(f"probe_reason={reason}", message)
                self.assertIn(f"probe_timed_out={timed_out}", message)
                self.assertIn(f"probe_exit_code={exit_code}", message)
                self.assertIn("probe_stderr=libmspti.so: undefined symbol", message)
        with (
            patch.object(cann_abi, "run_owned", side_effect=OSError("cannot spawn probe")),
            self.assertRaisesRegex(ProfilerUsageError, "probe_error=cannot spawn probe"),
        ):
            self.prepare()
        with (
            patch.object(cann_abi, "run_owned", side_effect=TimeoutError("deadline exhausted")),
            self.assertRaisesRegex(TimeoutError, "deadline exhausted"),
        ):
            self.prepare()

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
        with patch.object(cann_abi._host_exec, "which_native", return_value="/host/bin/msprof"):
            self.assertIsNone(cann_abi.capability_matrix(install, allow_host_msprof=False)["msprof"])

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

        started = time.monotonic()
        elapsed = 0.0

        def sleep(seconds):
            nonlocal elapsed
            elapsed += 30.0 if elapsed < 300.0 else seconds

        with (
            patch.object(native_capture, "capability_matrix", return_value={"native_shim": True}),
            patch.object(native_capture, "ensure_capture_shim_binary", return_value=self.tmp / "shim.so"),
            patch.object(native_capture, "time", SimpleNamespace(monotonic=lambda: started + elapsed, sleep=sleep)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.prepare()
            report_path = self.tmp / "report.json"
            capture_cli.main([
                *opts, "--outer-timeout-s", "321", "--cann-root", str(self.root),
                "--shm-dir", str(self.tmp), "--output-dir", str(self.tmp / "out"),
                "--output", str(report_path),
            ])
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIn("warmup_timeout_exceeded:300.0s", report["notes"])
        self.assertGreaterEqual(elapsed, 300.0)

    def test_partial_arch_acl_falls_back_to_complete_root_acl_headers(self):
        partial_arch_acl = self.arch / "include" / "acl" / "acl_rt.h"
        partial_arch_acl.parent.mkdir(parents=True, exist_ok=True)
        partial_arch_acl.touch()
        install = cann_abi.discover_cann9(self.root)
        self.assertEqual(install.acl_include_dir, self.root / "include")
        with patch.object(cann_abi, "run_owned", return_value=ProcessOutcome(
            OutcomeState.SUCCEEDED, 0, b"", b"", False, False, False, False, 0.0,
        )):
            cap = cann_abi.capability_matrix(install)
        self.assertTrue(cap["native_shim"])
        self.assertEqual(cap["missing_paths"], [])


if __name__ == "__main__":
    unittest.main()
