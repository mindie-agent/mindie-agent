# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""PG-16 through PG-18 for the complete read-only reconciliation ruler."""

import csv
from dataclasses import asdict, replace
from hashlib import sha256
from json import dumps

from mindie_agent.profiler.analyze.accounting import account_window
from mindie_agent.profiler.reconcile.ingest import decode_accounting, read_kernel_details
from mindie_agent.profiler.sources.events import Event, Window
from mindie_agent.sim.ir import canonical_sha256
from mindie_agent.sim.reconciliation import ProfilerCapture, reconcile_four_layer
from tests.property_guards.conftest import ASSETS, tree_digest


def _capture(path, source, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)", "Wait Time(us)"))
        for row in rows:
            writer.writerow((row.name, row.kernel_type, row.core_type, row.start_ns / 1000,
                             row.duration_us, row.wait_us))
    evidence = {row.name: row for row in rows}
    observed = tuple(replace(row, payload_bytes=evidence[row.name].payload_bytes,
                             region_id=evidence[row.name].region_id) for row in read_kernel_details(path))
    events = [Event("0", 0, row.name, row.kernel_type, "kernel", row.core_type, str(i), str(i), "0",
                    *row.interval_ns, "csv", "kernel_details", is_comm=row.core_type == "HCCL")
              for i, row in enumerate(observed)]
    accounting = account_window(events, Window(0, 100_000))
    decoded = decode_accounting({
        "observed_event_span_ms": accounting.observed_event_span_ns / 1e6,
        "device_busy_union_ms": accounting.busy_union_ns / 1e6,
        "device_activity_sum_ms": accounting.device_activity_sum_ns / 1e6,
        "exposed_comm_ms": accounting.exposed_comm_ns / 1e6,
        "device_uncovered_ms": accounting.device_uncovered_ns / 1e6,
    })
    digest = sha256(path.read_bytes()).hexdigest()
    return ProfilerCapture(f"capture://pg/model/{digest}", digest, "model", 0, source.capture_mode,
                           observed, decoded, source.driver_version)


def _identity(tmp_path, operands):
    receipt, plan, source = operands
    norm, comm = source.kernels
    # A second compute interval creates a real measured bubble between intervals.
    tail = replace(norm, name="Cast", kernel_type="Cast", start_ns=25_000, duration_us=5)
    physical_norm = plan.kernels_by_rank[0][1][0]
    abi = replace(physical_norm.abi_binding, aclnn_symbol="Cast")
    new_key = (0, 0, 0, "tail")
    physical_tail = replace(physical_norm, occurrence_key=new_key, abi_binding=abi)
    plan = replace(plan, kernels_by_rank=((0, (*plan.kernels_by_rank[0][1], physical_tail)),))
    kernel = replace(receipt.kernels[0], occurrence_key=new_key, aclnn_symbol="Cast", start_us=25, duration_us=5,
                     gap_vs_l_star_us=1)
    capture = _capture(tmp_path / "kernel_details.csv", source, (norm, comm, tail))
    summary = replace(receipt.summary, step_span_us=30, exposed_host_bubble_us=10)
    receipt = replace(receipt, physical_plan_sha256=plan.physical_plan_sha256,
                      kernels=(*receipt.kernels, kernel), summary=summary)
    return receipt, plan, capture, (norm, comm, tail)


def test_pg16_four_layer_identity(tmp_path, inputs):
    receipt, plan, capture, _ = _identity(tmp_path, inputs)
    report = reconcile_four_layer(receipt, plan, capture, scope="model", fit_capture_uris=())
    assert report.overall_step_ape_pct == report.overall_op_mape_pct == 0
    assert len(report.layer1_ops) == len(receipt.kernels)
    assert all(row.match_status == "matched" and row.ape_pct == 0 for row in report.layer1_ops)
    assert report.layer2_regions and all(row.subtotal_ape_pct == 0 for row in report.layer2_regions)
    comm, = report.layer3_comms
    assert comm.wire_bytes_ratio == 1
    assert comm.pred_total_comm_us == comm.obs_total_comm_us
    assert comm.pred_overlap_ratio == comm.obs_overlap_ratio
    host = report.layer4_host_bubble
    assert host.pred_device_busy_union_us == host.obs_device_busy_union_us == 20
    assert host.pred_exposed_host_bubble_us == host.obs_exposed_host_bubble_us == 10
    assert not host.suspected_driver_wait_bias
    assert report.regression_flags == ()


def test_pg17_perturbations_localize(tmp_path, inputs):
    receipt, plan, capture, rows = _identity(tmp_path, inputs)
    norm, comm, tail = rows
    path = tmp_path / "kernel_details.csv"

    def reconcile(rows):
        changed = _capture(path, capture, rows)
        return reconcile_four_layer(receipt, plan, changed, scope="model", fit_capture_uris=())

    scaled = reconcile((replace(norm, duration_us=15), comm, tail))
    assert next(row for row in scaled.layer1_ops if row.obs_kernel_name == norm.name).ratio_obs_over_pred == 1.5
    missing = reconcile((norm, comm))
    assert "missing_in_silicon" in missing.regression_flags
    assert any("Cast" in row.missing_pred_symbols for row in missing.layer2_regions)
    extra = replace(norm, name="aclnnDynamicQuantV2", kernel_type="DynamicQuantV2", start_ns=1000, duration_us=2)
    injected = reconcile((*rows, extra))
    assert "extra_in_silicon" in injected.regression_flags
    assert any(extra.name in row.extra_obs_kernels for row in injected.layer2_regions)
    moved = reconcile((norm, replace(comm, start_ns=12_000), tail))
    assert "collective_overlap_mismatch" in moved.regression_flags
    assert moved.layer3_comms[0].obs_overlap_ratio == 0
    waited = reconcile(tuple(replace(row, wait_us=row.wait_us + 284) for row in rows))
    assert waited.layer4_host_bubble.suspected_driver_wait_bias
    assert waited.layer4_host_bubble.obs_median_wait_time_us == 285
    assert "driver_wait_bias_detected" in waited.regression_flags


def test_pg18_reconciliation_is_read_only(tmp_path, inputs):
    receipt, plan, capture, _ = _identity(tmp_path, inputs)
    evidence = (receipt, plan.hardware_env, plan)

    def snapshot():
        capture_digest = sha256(dumps(asdict(capture), sort_keys=True).encode()).hexdigest()
        return tuple(map(canonical_sha256, evidence)), capture_digest, tree_digest(ASSETS), tree_digest(tmp_path)

    before = snapshot()
    reconcile_four_layer(receipt, plan, capture, scope="model", fit_capture_uris=())
    assert snapshot() == before
