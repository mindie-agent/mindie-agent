# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for in-place offline Ascend trace export."""

from __future__ import annotations

import json
import os
import sys
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from mindie_agent.core.outcome import OutcomeState
from mindie_agent.core.process import ProcessOutcome
from mindie_agent.profiler import ProfilerError, ProfilerUsageError, analyze_profile
from mindie_agent.profiler.capture import offline_export
from mindie_agent.profiler.cli.main import main

_KERNEL_CSV = "Name,Start Time(us),Duration(us),Accelerator Core\naclnnMatmul,0,10,AI_CORE\n"
_TASK_CSV = "kernel_name,kernel_type,task_start(us),task_time(us)\naclnnMatmul,AI_CORE,0,10\n"
_EXPORT_OK = ProcessOutcome(
    outcome=OutcomeState.SUCCEEDED, exit_code=0, stdout=b"", stderr=b"",
    stdout_truncated=False, stderr_truncated=False, timed_out=False, cancelled=False, elapsed_ms=0,
)


class TestOfflineExport(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.capture = self.root / "capture"
        self.capture.mkdir()
        self.tools = self.root / "tools"
        self.tools.mkdir()
        isolated = (
            "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR",
            "UV_CACHE_DIR", "TMPDIR",
        )
        env = dict.fromkeys(isolated, str(self.root))
        env.update(PATH=str(self.tools), PYTHONPATH=str(self.tools))
        self.enterContext(patch.dict(os.environ, env))
        for name in tuple(os.environ):
            if name.startswith("MINDIE_"):
                del os.environ[name]
        self.enterContext(patch.object(
            offline_export, "discover_cann9", side_effect=ProfilerUsageError("no test toolkit"),
        ))

    def _torch_module(self, source):
        package = self.tools / "torch_npu"
        profiler = package / "profiler"
        profiler.mkdir(parents=True)
        (package / "__init__.py").touch()
        (profiler / "__init__.py").touch()
        (profiler / "profiler.py").write_text(source, encoding="utf-8")

    def _ascend_dir(self, index=0):
        rank = self.capture / f"rank_{index}_ascend_pt"
        (rank / "PROF_nested").mkdir(parents=True)
        return rank

    def _msprof(self, body):
        executable = self.tools / "msprof"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import sys\nfrom pathlib import Path\n"
            "assert len(sys.argv) == 3 and sys.argv[1] == '--export=on'\n"
            "assert sys.argv[2].startswith('--output=')\n"
            "root = Path(sys.argv[2].split('=', 1)[1])\n"
            + body,
            encoding="utf-8",
        )
        executable.chmod(0o755)

    def test_torch_export_then_csv_analysis(self):
        rank = self._ascend_dir()
        self._torch_module(
            "from pathlib import Path\n"
            "def analyse(*, profiler_path, max_process_number, export_type):\n"
            "    assert max_process_number == 4 and export_type == ['text', 'db']\n"
            "    output = Path(profiler_path) / 'ASCEND_PROFILER_OUTPUT'\n"
            "    output.mkdir()\n"
            f"    (output / 'kernel_details.csv').write_text({_KERNEL_CSV!r})\n"
        )
        self.assertEqual(
            offline_export.find_unparsed_raw_trace_dirs(self.capture),
            {"ascend_pt": [rank], "prof": []},
        )
        report = analyze_profile(self.capture, source="csv", full_range=True)
        self.assertEqual(report["offline_exported_dirs"], [str(rank)])
        self.assertEqual(report["window_accounting"][0]["event_count"], 1)
        self.assertEqual(offline_export.find_unparsed_raw_trace_dirs(self.capture), {"ascend_pt": [], "prof": []})

    @unittest.skipUnless(sys.platform == "linux", "msprof executable fixture requires Linux")
    def test_msprof_export_then_auto_analysis(self):
        raw = self.capture / "PROF_standalone"
        (raw / "device_0").mkdir(parents=True)
        self._msprof(
            "output = root / 'mindstudio_profiler_output'\n"
            "output.mkdir()\n"
            f"(output / 'task_time_slice.csv').write_text({_TASK_CSV!r})\n"
        )
        report = analyze_profile(self.capture, source="auto", full_range=True)
        self.assertEqual(report["offline_exported_dirs"], [str(raw)])
        self.assertEqual(report["window_accounting"][0]["event_count"], 1)

    def test_framework_layout_exports_trace(self):
        raw = self.capture / "rank_0"
        (raw / "FRAMEWORK").mkdir(parents=True)
        (raw / "PROF_nested").mkdir()
        trace = json.dumps([{"name": "kernel", "cat": "kernel", "ph": "X", "ts": 0, "dur": 10,
                             "pid": 1, "tid": 2}])
        self._torch_module(
            "from pathlib import Path\n"
            "def analyse(*, profiler_path, **kwargs):\n"
            "    output = Path(profiler_path) / 'ASCEND_PROFILER_OUTPUT'\n"
            "    output.mkdir()\n"
            f"    (output / 'trace_view.json').write_text({trace!r})\n"
        )
        report = analyze_profile(self.capture, source="trace", full_range=True)
        self.assertEqual(report["offline_exported_dirs"], [str(raw)])
        self.assertEqual(report["window_accounting"][0]["event_count"], 1)
        (self.capture / "rank_1_ascend_pt" / "FRAMEWORK").mkdir(parents=True)
        with (
            patch.object(offline_export, "export_raw_trace_dirs") as export,
            self.assertRaisesRegex(ProfilerUsageError, "source=csv"),
        ):
            analyze_profile(self.capture, source="csv", full_range=True)
        export.assert_not_called()

    def test_missing_torch_npu_fails_loudly(self):
        self._ascend_dir()
        (self.tools / "torch_npu.py").write_text(
            "raise ModuleNotFoundError('No module named torch_npu')\n", encoding="utf-8",
        )
        with self.assertRaisesRegex(ProfilerError, "ModuleNotFoundError: No module named torch_npu"):
            analyze_profile(self.capture, source="csv", full_range=True)

    def test_missing_analyse_fails_loudly(self):
        self._ascend_dir()
        self._torch_module("")
        with self.assertRaisesRegex(ProfilerError, "analyse is unavailable"):
            analyze_profile(self.capture, full_range=True)

    def test_missing_msprof_fails_loudly(self):
        (self.capture / "PROF_missing" / "device_0").mkdir(parents=True)
        with self.assertRaisesRegex(ProfilerUsageError, "msprof is required"):
            analyze_profile(self.capture, full_range=True)

    @unittest.skipUnless(sys.platform == "linux", "msprof executable fixture requires Linux")
    def test_msprof_nonzero_fails_loudly(self):
        (self.capture / "PROF_failing" / "host").mkdir(parents=True)
        self._msprof("sys.exit('export failure')\n")
        with self.assertRaisesRegex(ProfilerError, "exit 1.*export failure"):
            analyze_profile(self.capture, full_range=True)

    def test_successful_export_without_artifacts_fails(self):
        self._ascend_dir()
        self._torch_module("def analyse(**kwargs): pass\n")
        with self.assertRaisesRegex(ProfilerError, "produced no parsed artifacts"):
            analyze_profile(self.capture, full_range=True)

    def test_export_deadline_fails_loudly(self):
        self._ascend_dir()
        self._torch_module("def analyse(**kwargs):\n    import time\n    time.sleep(10)\n")
        with self.assertRaisesRegex(ProfilerError, "analyse timed out"):
            analyze_profile(self.capture, full_range=True, offline_export_timeout_s=0.25)

    def test_eight_rank_exports_overlap_with_individual_deadlines(self):
        ranks = [self._ascend_dir(index) for index in range(8)]
        ready = Barrier(len(ranks), timeout=5)

        def export(spec):
            ready.wait()
            rank = Path(spec.argv[3])
            output = rank / "ASCEND_PROFILER_OUTPUT"
            output.mkdir()
            (output / "kernel_details.csv").write_text(_KERNEL_CSV, encoding="utf-8")
            return _EXPORT_OK

        with patch.object(offline_export, "run_owned", side_effect=export) as owned:
            report = offline_export.export_raw_trace_dirs(self.capture, jobs=8)

        self.assertEqual(report["offline_exported_dirs"], [str(rank) for rank in ranks])
        self.assertEqual(report["csv_dir_count"], 8)
        self.assertEqual(report["missing_csv_dirs"], [])
        specs = [call.args[0] for call in owned.call_args_list]
        self.assertEqual(len({id(spec.deadline) for spec in specs}), 8)
        self.assertEqual({spec.argv[-1] for spec in specs}, {"4"})

    def test_interrupted_export_cleans_stale_journals_and_skips_queued_ranks(self):
        rank = self._ascend_dir()
        later_rank = self._ascend_dir(1)
        outputs = [rank / "ASCEND_PROFILER_OUTPUT", rank / "mindstudio_profiler_output"]
        journals = [
            output / f"unfinished.db-{suffix}"
            for output in outputs for suffix in ("journal", "wal", "shm")
        ]
        for output in outputs:
            output.mkdir()
        for journal in journals:
            journal.write_bytes(b"stale")
        interrupted = TimeoutError("interrupted vendor export")

        def export(spec):
            self.assertEqual(spec.argv[3], str(rank))
            self.assertTrue(all(not journal.exists() for journal in journals))
            (outputs[0] / "unfinished.db").write_bytes(b"unfinished")
            (outputs[1] / "unfinished.db").touch()
            for journal in journals:
                journal.write_bytes(b"interrupted")
            raise interrupted

        with patch.object(offline_export, "run_owned", side_effect=export) as owned:
            with self.assertRaises(TimeoutError) as caught:
                offline_export.export_raw_trace_dirs(self.capture, max_process_number=1)

        self.assertIs(caught.exception, interrupted)
        owned.assert_called_once()
        self.assertFalse((later_rank / "ASCEND_PROFILER_OUTPUT").exists())
        self.assertTrue(all(not journal.exists() for journal in journals))
        self.assertFalse((outputs[0] / "unfinished.db").exists())
        self.assertFalse((outputs[1] / "unfinished.db").exists())
        self.assertEqual(
            offline_export.find_unparsed_raw_trace_dirs(self.capture),
            {"ascend_pt": [rank, later_rank], "prof": []},
        )

    def test_interrupted_export_cleanup_error_preserves_original_exception(self):
        rank = self._ascend_dir()
        original = TimeoutError("timed out during export")

        def fail_cleanup(output, *, after_failure=False):
            if after_failure:
                raise ProfilerError("cleanup failed")
            return True

        with (
            patch.object(offline_export, "_clean_stale_journals", side_effect=fail_cleanup),
            patch.object(offline_export, "run_owned", side_effect=original),
            self.assertRaises(TimeoutError) as caught,
        ):
            offline_export.export_raw_trace_dirs(self.capture, max_process_number=1)

        self.assertIs(caught.exception, original)
        notes = getattr(caught.exception, "__notes__", [])
        self.assertTrue(any("cleanup failed" in note for note in notes))

    def test_failed_export_poisoned_db_cleaned_so_retry_still_exports_rank(self):
        rank = self._ascend_dir()
        output = rank / "ASCEND_PROFILER_OUTPUT"
        calls = 0

        def export(spec):
            nonlocal calls
            calls += 1
            output.mkdir(exist_ok=True)
            if calls == 1:
                (output / "ascend_pytorch_profiler.db").write_bytes(b"partial")
                (output / "ascend_pytorch_profiler.db-wal").write_bytes(b"hot wal")
                raise ProfilerError("simulated crash")
            (output / "kernel_details.csv").write_text(_KERNEL_CSV, encoding="utf-8")
            return _EXPORT_OK

        with patch.object(offline_export, "run_owned", side_effect=export):
            with self.assertRaisesRegex(ProfilerError, "simulated crash"):
                offline_export.export_raw_trace_dirs(self.capture, max_process_number=1)
            self.assertFalse((output / "ascend_pytorch_profiler.db").exists())
            self.assertFalse((output / "ascend_pytorch_profiler.db-wal").exists())
            report = offline_export.export_raw_trace_dirs(self.capture, max_process_number=1)

        self.assertEqual(calls, 2)
        self.assertEqual(report["offline_exported_dirs"], [str(rank)])
        self.assertEqual(report["csv_dir_count"], 1)

    def test_coverage_counts_parsed_csv_and_reports_db_and_trace_only_ranks(self):
        csv_rank = self.capture / "rank_0"
        output = csv_rank / "ASCEND_PROFILER_OUTPUT"
        output.mkdir(parents=True)
        (output / "kernel_details.csv").write_text(_KERNEL_CSV, encoding="utf-8")
        db_rank = self._ascend_dir(1)
        trace_rank = self._ascend_dir(2)
        wal = db_rank / "ASCEND_PROFILER_OUTPUT" / "ascend_pytorch_profiler.db-wal"

        def export(spec):
            rank = Path(spec.argv[3])
            output = rank / "ASCEND_PROFILER_OUTPUT"
            output.mkdir()
            if rank == db_rank:
                (output / "ascend_pytorch_profiler.db").write_bytes(b"db artifact")
                wal.write_bytes(b"existing journal")
                (output / "kernel_details.csv").touch()
            else:
                self.assertEqual(rank, trace_rank)
                (output / "trace_view.json").write_text("[]", encoding="utf-8")
            return _EXPORT_OK

        with patch.object(offline_export, "run_owned", side_effect=export) as owned:
            report = offline_export.export_raw_trace_dirs(self.capture)
            repeated = offline_export.export_raw_trace_dirs(self.capture)
        self.assertEqual(owned.call_count, 2)
        self.assertEqual(report, {
            "offline_exported_dirs": [str(db_rank), str(trace_rank)],
            "coverage_by_dir": {
                str(csv_rank): {"csv": True, "db": False, "trace_view": False},
                str(db_rank): {"csv": False, "db": True, "trace_view": False},
                str(trace_rank): {"csv": False, "db": False, "trace_view": True},
            },
            "csv_dir_count": 1,
            "db_dir_count": 1,
            "trace_view_dir_count": 1,
            "missing_csv_dirs": [str(db_rank), str(trace_rank)],
        })
        self.assertEqual(repeated, {**report, "offline_exported_dirs": []})
        self.assertEqual(wal.read_bytes(), b"existing journal")

    def test_export_rejects_invalid_jobs(self):
        for jobs in (0, -1, True, 1.5, "8"):
            with self.subTest(jobs=jobs), self.assertRaisesRegex(ProfilerUsageError, "jobs must be a positive integer"):
                offline_export.export_raw_trace_dirs(self.capture, jobs=jobs)

    def test_parsed_bundle_skips_export_even_with_raw_siblings(self):
        self._ascend_dir()
        parsed = self.capture / "rank_1" / "ASCEND_PROFILER_OUTPUT"
        parsed.mkdir(parents=True)
        (parsed / "kernel_details.csv").write_text(_KERNEL_CSV, encoding="utf-8")
        with patch.object(offline_export, "export_raw_trace_dirs") as export:
            report = analyze_profile(self.capture, source="csv", full_range=True)
            with self.assertRaisesRegex(ProfilerUsageError, "source=trace"):
                analyze_profile(self.capture, source="trace", full_range=True)
        export.assert_not_called()
        self.assertNotIn("offline_exported_dirs", report)

    def test_export_raw_cli(self):
        rank = self._ascend_dir()
        self._torch_module(
            "from pathlib import Path\n"
            "def analyse(*, profiler_path, max_process_number, export_type):\n"
            "    assert max_process_number == 2\n"
            "    output = Path(profiler_path) / 'ASCEND_PROFILER_OUTPUT'\n"
            "    output.mkdir()\n"
            f"    (output / 'kernel_details.csv').write_text({_KERNEL_CSV!r})\n"
        )
        stdout, stderr = StringIO(), StringIO()
        code = main(
            ["export-raw", "--root", str(self.capture), "--max-process-number", "2"],
            stdout=stdout, stderr=stderr,
        )
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())["offline_exported_dirs"], [str(rank)])

    def test_wrapper_prof_dir_discovers_nested_ascend_pt_and_empty_prof_ignored(self):
        nested = self.capture / "PROF_experiment" / "rank_0_ascend_pt" / "PROF_0001" / "device_0"
        nested.mkdir(parents=True)
        standalone = self.capture / "PROF_outer" / "PROF_0002" / "host"
        standalone.mkdir(parents=True)
        (self.capture / "PROF_empty").mkdir()
        found = offline_export.find_unparsed_raw_trace_dirs(self.capture)
        self.assertEqual(found["ascend_pt"], [self.capture / "PROF_experiment" / "rank_0_ascend_pt"])
        self.assertEqual(found["prof"], [self.capture / "PROF_outer" / "PROF_0002"])

    def test_cli_rejects_nonfinite_or_nonpositive_timeout_budgets(self):
        import time
        from mindie_agent.profiler.cli import main as cli_main

        for bad in ("inf", "-inf", "nan", "0", "-1"):
            with self.subTest(bad=bad):
                for deadline in (None, time.monotonic() + 5.0):
                    with self.assertRaisesRegex(ProfilerUsageError, "timeout must be finite and > 0"):
                        cli_main._remaining_budget(deadline, float(bad))
                for argv in (
                    ["export-raw", "--root", str(self.capture), f"--timeout-s={bad}"],
                    ["analyze", "--root", str(self.capture), "--full-range", f"--offline-export-timeout-s={bad}"],
                ):
                    stdout, stderr = StringIO(), StringIO()
                    self.assertEqual(main(argv, stdout=stdout, stderr=stderr), 2)
                    self.assertIn("timeout must be finite and > 0", stderr.getvalue())
