# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""L1 analytical work, physical supply, and C11 scheduling against Python."""

import csv
from dataclasses import replace
from statistics import median
from time import perf_counter

import pytest
from mindie_agent.sim import api, target_operators
from mindie_agent.sim.prediction.collectives.protocol import lower_collective
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.network.peaks import (
    analyze_operator_row,
    extract_hardware_peaks,
)
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.step import StepRequest
from tests.perf.conftest import DEEPSEEK, GDN, KIMI, QWEN_DENSE, QWEN_MOE, ROOT

pytestmark = pytest.mark.tier0


def _decode_origin(workload):
    case = workload.compose()
    request = StepRequest("decode", tokens=1, context=workload.seq_len,
                          sequences=workload.batch, scope="model")
    return case, api.evaluate_origin(case, request=request)


@pytest.mark.parametrize(("workload", "suffix", "work_metric", "expected"), [
    pytest.param(QWEN_DENSE, "qkv", "flops", 2 * 2 * 5120 * 5120, id="a2-qkv-gemm"),
    pytest.param(QWEN_DENSE, "attention", "flops", 4 * 2 * 257 * 32 * 128, id="a2-fia"),
    # The two sequences each scan 272 physical KV rows after 16-row alignment.
    pytest.param(DEEPSEEK, "latent_attention_batch", "flops", 2 * 2 * 272 * 32 * (576 + 512),
                 id="a3-absorbed-mla"),
    pytest.param(QWEN_MOE, "expert_up", "flops", 2 * 10 * 768 * 2048, id="a3-moe-gmm"),
    # FP32 state cast plus two dot products, decay/update/copy, and token transforms.
    pytest.param(GDN, "decode_recurrent_scan", "vector_ops",
                 2 * 16 * (128 * 128 + (2 * (2 * 128 - 1) + 4 * 128 + 3) * 128 + 7 * 128),
                 id="a5-gdn-recurrent"),
])
def test_decode_operator_work_formula(workload, suffix, work_metric, expected, perf):
    perf.scenario(workload)
    op_id = f"s0.l0.{suffix}"
    with perf.stage(f"decode/lower/{op_id}"):
        _, origin = _decode_origin(workload)
        matches = [row for row in origin.bundle.operators if row.occurrence.op_id == op_id]
        perf.check("operator_count", 1, len(matches), culprit=f"topology: {op_id}")
        row = matches[0]
        local_shape = (
            row.logical_op.value.logical_outputs[0].shape
            if row.logical_op.present and row.logical_op.value.logical_outputs else ()
        )
        perf.check(work_metric, expected, getattr(row, work_metric),
                   culprit=f"compute: {op_id} ({row.recipe})", relation="close",
                   details={"local_shape": local_shape})


@pytest.mark.parametrize("workload", [QWEN_DENSE, QWEN_MOE, GDN], ids=["A2", "A3", "A5"])
def test_directional_memory_and_cube_vector_capacity(workload, perf):
    perf.scenario(workload)
    with perf.stage("decode/physical_utilization"):
        case, origin = _decode_origin(workload)
        if workload == QWEN_DENSE:
            perf.check("hbm_capacity_bytes", 64 * 2**30, case.machine.dies[0].memory_bytes,
                       culprit="memory: Ascend910B4-1 physical HBM")
        by_id = {metric.occurrence_id: metric for metric in origin.evaluation.occurrence_metrics}
        reads = writes = cube_ops = vector_ops = 0
        for row in origin.bundle.operators:
            o = row.occurrence
            if o.rank is None or row.dur_ns <= 0:
                continue
            node = f"r{o.replica}:s{o.stage}:d{o.rank}:{o.op_id}"
            metric = by_id[node]
            die = next(die for die in case.machine.dies if die.rank == o.rank)
            paths = datapath_for_die(die)
            seconds = metric.duration_ns / 1e9
            read = metric.hbm_read_bytes / (paths.hbm_read_bytes_per_s * seconds)
            write = metric.hbm_write_bytes / (paths.hbm_write_bytes_per_s * seconds)
            for name, expected in (("read_mbu", read), ("write_mbu", write),
                                   ("two_row_mbu", max(read, write) + paths.hbm_rw_alpha * min(read, write))):
                perf.check(name, expected, getattr(metric, name).value, relation="close",
                           culprit=f"memory: {node}")
            reads += read > 0
            writes += write > 0
            if row.flops and row.flops == metric.useful_cube_ops:
                perf.check("cube_mfu", row.flops / (row.cube_peak_flops_per_s * seconds),
                           metric.cube_mfu.value, relation="close", culprit=f"compute: {node}")
                cube_ops += 1
            if row.vector_ops and row.logical_op.present and not row.link_bytes and not vector_ops:
                # The descriptive analysis exposes nominal vector utilization even when
                # the occurrence receipt cannot qualify issued-vector supply.
                logical = row.logical_op.value
                peaks = extract_hardware_peaks(case, stage=o.stage, replica=o.replica)
                op = {
                    "op_id": logical.op_id, "family": row.family, "recipe": row.recipe,
                    "stage": logical.stage, "dtype": row.dtype,
                    "flops": row.flops, "vector_ops": row.vector_ops,
                    "hbm_bytes": row.hbm_total_bytes, "mte2_bytes": row.mte2_bytes,
                    "mte3_bytes": row.mte3_bytes, "link_bytes": row.link_bytes,
                    "metadata": (),
                }
                analyzed = analyze_operator_row({"operator": op, "duration_ms": row.dur_us / 1000}, case)
                expected = row.vector_ops / (peaks["vector_peak_ops_per_s"] * row.dur_us / 1e6)
                perf.check("vector_util", expected, analyzed["vec_mfu"], relation="close",
                           culprit=f"compute: {node} AIV nominal supply")
                vector_ops += 1
        for metric, count in (("read_rows", reads), ("write_rows", writes),
                              ("cube_rows", cube_ops), ("vector_rows", vector_ops)):
            perf.check(metric, 0, count, relation="gt", culprit="decode/physical utilization coverage")


def test_cube_vector_intersection_from_a3_fia_capture(perf):
    workload = replace(QWEN_MOE, model="qwen3.6-27b", tp=2, ep=1, batch=1,
                       seq_len=16384, layers=4)
    perf.scenario(workload)
    with perf.stage("prefill/FIA/cube_vector_overlap"):
        capture = ROOT / "tests/profiler/fixtures/attention_cache_contracts/a3_qwen36.csv"
        with capture.open(newline="", encoding="utf-8") as stream:
            sampled = next(row for row in csv.DictReader(stream) if row["Task ID"] == "10111")
        measurement = {"aic_mac_time_us": float(sampled["aic_mac_time(us)"]),
                       "aiv_vec_time_us": float(sampled["aiv_vec_time(us)"]),
                       "compute_span_us": float(sampled["Duration(us)"])}
        case = workload.compose()
        operators = target_operators(case, phase="prefill", tokens=8192, context=0,
                                     sequences=1, scope="model")
        op = next(op for op in operators if op.family == "attention")
        efficiency = analyze_operator_row({"operator": op.to_dict(),
                                           "duration_ms": measurement["compute_span_us"] / 1000},
                                          case, pmu=measurement)
        intersection = sum((808.023, 675.103)) - 1284.154
        perf.check("cube_vector_overlap_ratio", intersection / 675.103,
                   efficiency["cv_overlap_ratio"], relation="close",
                   culprit=f"compute: {op.op_id}/{sampled['Name']} task 10111",
                   details=measurement)


@pytest.mark.parametrize(("workload", "ranks", "algorithm", "rounds", "peak"), [
    pytest.param(QWEN_MOE, (0, 1, 2, 3), "ring", 3, 196e6, id="a3-hccs-ring"),
    pytest.param(QWEN_MOE, (0, 1), "halving_doubling", 1, 270e6, id="a3-sio-hd"),
    pytest.param(KIMI, (0, 1, 2, 3), "mesh", 1, 56e6, id="a5-ub-mesh"),
])
def test_hccl_allreduce_rounds_and_physical_cost(workload, ranks, algorithm, rounds, peak, perf):
    perf.scenario(workload)
    with perf.stage(f"allreduce/{algorithm}"):
        case = workload.compose()
        topology = Topology(case.machine, case.runtime.parallel)
        api_bytes = 16 * 2**20
        lowered = lower_collective("allreduce", ranks, topology, api_bytes,
                                   collective_algorithm=algorithm, dtype="bf16")
        perf.check("algorithm", algorithm, lowered.band.algorithm, culprit=f"comm: ranks {ranks}")
        for phase in lowered.phases:
            perf.check("collective_rounds", rounds, phase.rounds, culprit=f"comm: {algorithm}/{phase.name}")
        perf.check("logical_payload_bytes", 2 * (len(ranks) - 1) * api_bytes,
                   lowered.total_payload_bytes, culprit=f"comm: {algorithm}/reduce-scatter+all-gather")
        transport = lowered.evaluated_transport_receipt(op_id="tp_allreduce")
        resources = transport["resources"]
        directional = {key: row for key, row in resources.items() if row["kind"] == (
            "pair" if algorithm == "mesh" else "tx_port")}
        perf.check("directed_link_count", 0, len(directional), relation="gt", culprit=f"comm: {algorithm}")
        for key, row in directional.items():
            link_peak = 270e6 if "d2d_intra_package" in key else peak
            perf.check("physical_link_bytes_per_ms", link_peak, row["physical_capacity_bytes_per_ms"],
                       culprit=f"comm: {algorithm}/{key}")
            perf.check("directed_wire_service_ms", row["wire_bytes"] / link_peak, transport["bound_ms"],
                       relation="ge", culprit=f"comm: {algorithm}/{key}")


def _replay_moe_cohorts(backend, resources, up, down, cohorts):
    engine = Engine(resources, backend=backend)
    try:
        start = perf_counter()
        events = []
        for cohort in range(cohorts):
            gate = engine.submit(f"cohort[{cohort}]:{up.occurrence.op_id}",
                                 {"cube": up.flops, "hbm": up.hbm_read_bytes}, release=cohort * 0.0001)
            output = engine.submit(f"cohort[{cohort}]:{down.occurrence.op_id}",
                                   {"cube": down.flops, "hbm": down.hbm_read_bytes}, after=(gate,))
            events.extend((gate, output))
        engine.advance()
        elapsed = (perf_counter() - start) * 1000
        return elapsed, engine.completed_count, engine.now, tuple(e.time for e in events), engine.accel_status()
    finally:
        engine.close()


@pytest.mark.tier1
def test_c11_moe_cohort_parity_and_speedup(perf, tmp_path, monkeypatch):
    perf.scenario(QWEN_MOE, "sim.c11")
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(tmp_path / "c11-cache"))
    with perf.stage("decode/moe/c11_prepare"):
        case, origin = _decode_origin(QWEN_MOE)
        rows = {row.occurrence.op_id: row for row in origin.bundle.operators}
        up, down = rows["s0.l0.expert_up"], rows["s0.l0.expert_down"]
        peaks = extract_hardware_peaks(case)
        resources = (Resource("cube", case.machine.dies[0].peak("bf16") / 1000),
                     Resource("hbm", peaks["hbm_peak_bytes_per_s"] / 1000))
        engine = Engine(resources, backend="c")  # Production loader builds in the isolated cache.
        engine.close()
    cohorts = 128
    timings = {"python": [], "c": []}
    for _ in range(3):
        results = {}
        for backend in timings:
            with perf.stage(f"decode/moe/engine_{backend}"):
                result = _replay_moe_cohorts(backend, resources, up, down, cohorts)
                timings[backend].append(result[0])
                results[backend] = result
        _, count_py, total_py, events_py, stats_py = results["python"]
        _, count_c, total_c, events_c, stats_c = results["c"]
        culprit = "compute: _engine_accel C11 expert_up→expert_down cohort scheduling"
        perf.check("python_native_steps", 0, stats_py["native_steps"], culprit=culprit)
        perf.check("c11_native_steps", 0, stats_c["native_steps"], relation="gt",
                   culprit=culprit, details={"fallback_reason": stats_c["fallback_reason"]})
        perf.check("operator_count_python", 2 * cohorts, count_py, culprit=culprit)
        perf.check("operator_count_c11", count_py, count_c, culprit=culprit)
        perf.check("total_duration_ns", round(total_py * 1e6), round(total_c * 1e6), culprit=culprit)
        for i, (reference, actual) in enumerate(zip(events_py, events_c, strict=True)):
            operator = up if i % 2 == 0 else down
            perf.check("operator_finish_ms", reference, actual, relation="close", rel=1e-6,
                       culprit=f"{culprit}: cohort[{i // 2}]/{operator.occurrence.op_id}")
    perf.check("c11_speedup_x", 2.5, median(timings["python"]) / median(timings["c"]),
               relation="gt", culprit=culprit, details={"samples_ms": timings})
