# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""PG-12 through PG-15 at the profiler and reconciliation boundaries."""

import math
import random

from mindie_agent.profiler.analyze.accounting import account_window, union_length
from mindie_agent.profiler.bench.observations import observation_row_v2
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.profiler.sources.events import Event, Window
from mindie_agent.sim.reconciliation.campaign_integrity import normalize_observation_row_us
from scripts.ci.check_sim_hub_dag import audit
from tests.property_guards.conftest import ROOT, property_examples


def test_pg12_interval_accounting():
    def check(seed):
        rng = random.Random(seed)
        events = []
        for i in range(24):
            start = rng.randrange(200)
            comm = i % 3 == 0
            events.append(Event("0", 0, str(i), "test", "test", "HCCL" if comm else "AIV", str(i % 4),
                                str(i), "0", start, start + rng.randrange(1, 60), "csv", "kernels",
                                is_comm=comm, is_aicpu=i % 5 == 1))
        accounting = account_window(events, Window(0, 260))
        comm_union = union_length([(e.start_ns, e.end_ns) for e in events if e.is_comm])
        assert 0 <= accounting.busy_union_ns <= accounting.observed_event_span_ns
        assert accounting.busy_union_ns <= accounting.device_activity_sum_ns
        assert accounting.device_uncovered_ns == accounting.observed_event_span_ns - accounting.busy_union_ns
        assert 0 <= accounting.exposed_comm_ns <= comm_union
        assert 0 <= accounting.underfeed_ratio <= 1
        rng.shuffle(events)
        assert accounting == account_window(events, Window(0, 260))

    property_examples(check, upper=2**32, name="pg12_interval_accounting")


def test_pg13_observation_units_and_qualification():
    def check(ticks):
        duration_ms = ticks / 8192
        for timing, qualified in (("device_event", True), ("device_event", False), ("host_fallback", True)):
            row = observation_row_v2(
                env_fingerprint_id="test", canonical_key_digest="key", acquisition_uid="acq",
                observed_clock_mhz=None, clock_operator="none", capture_mode="eager", plan_id="plan",
                case={"case_id": "sample"}, run_id="run", boundary="operator", timing_mode=timing,
                residency="cold", trial=0, repeat_index=0, duration_ms=duration_ms, source="test",
                qualified=qualified,
            )
            decoded = normalize_observation_row_us(row, expected_boundary="operator")
            if qualified and timing == "device_event":
                assert math.isclose(decoded, duration_ms * 1000, rel_tol=0, abs_tol=1e-6)
            else:
                assert decoded is None

    property_examples(check, upper=1_000_000, name="pg13_observation_units")


def test_pg14_msprof_kernel_csv(tmp_path):
    cores = {"AI_CORE": "AIC", "AI_VECTOR_CORE": "AIV", "MIX_AIC": "MIX", "MIX_AIV": "MIX", "AI_CPU": "AICPU"}
    path = tmp_path / "kernel_details.csv"

    def check(width):
        rows = [f'kernel_{i},N/A,{core},{i}.125\t,0.750\t,0.125,"""{width},64;64,32"""\n'
                for i, core in enumerate(cores)]
        header = "Name,Type,Accelerator Core,Start Time(us),Duration(us),Wait Time(us),Input Shapes\n"
        path.write_text(header + "".join(reversed(rows)), encoding="utf-8")
        parsed = read_kernel_details(path)
        assert len(parsed) == len(cores)
        for i, (row, expected) in enumerate(zip(parsed, cores.values(), strict=True)):
            assert (row.name, row.core_type, row.start_ns) == (f"kernel_{i}", expected, 1000 * i + 125)
            assert (row.duration_us, row.wait_us, row.input_shapes) == (0.75, 0.125, ((width, 64), (64, 32)))

    property_examples(check, upper=8192, name="pg14_msprof_kernel_csv")


def test_pg15_calibration_import_firewall():
    result = audit(ROOT, "hub")
    assert not result["scan_errors"]
    assert [edge for edge in result["forbidden_edges"] if edge["rule"] == "D8"] == []
