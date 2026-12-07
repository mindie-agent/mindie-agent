# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""PD sweep geometry and finite-arrival regressions."""
from dataclasses import replace

import pytest
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim import api
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.disaggregated.handoff import compute_pd_handoff_plan
from mindie_agent.sim.sweep.pd import (
    _prefill_prefix_split,
    _prefill_workspace_tokens,
    sweep_pd_disaggregation_ratios,
)


@pytest.fixture(scope="module")
def pd_cases():
    options = dict(layers=1, tp=2, prompt_tokens=32, output_tokens=2, quant="bf16", kv_cache_dtype="bf16")
    return (
        api.compose_case("qwen3-32b", "a3", options={**options, "role": "pd_prefill", "ttft_slo_ms": 100}),
        api.compose_case("qwen3-32b", "a3", options={**options, "role": "pd_decode", "tpot_slo_ms": 100}),
    )


def test_prefill_uses_prefix_suffix_and_input_token_cap(pd_cases):
    prefill, _ = pd_cases
    request = replace(prefill.workload.requests[0], prefix_tokens=32)
    prefill = replace(prefill, workload=replace(prefill.workload, requests=(request,)))
    assert _prefill_prefix_split(prefill, 32) == (1, 31)
    runtime = replace(prefill.runtime, enable_chunked_prefill=True,
                      max_num_batched_tokens=32, max_num_input_tokens=Slot.of(8))
    assert _prefill_workspace_tokens(replace(prefill, runtime=runtime), 24) == 8


@pytest.mark.case_timeout(150)
def test_pd_sweep_finite_arrivals_raise_latency_and_fail_tpot_sla(pd_cases):
    options = dict(total_dies=4, prompt_tokens=32, output_tokens=2, max_sequences_per_dp=1,
                   ttft_sla_ms=100, tpot_sla_ms=20, kv_transfer_bw_gbps=25, arrival_scv=0)
    low, = sweep_pd_disaggregation_ratios(*pd_cases, **options, arrival_rps=20)["ratios"]
    high, = sweep_pd_disaggregation_ratios(*pd_cases, **options, arrival_rps=500)["ratios"]
    assert high["replay_request_count"] == low["replay_request_count"] > 1
    assert high["effective_ttft_ms"] > low["effective_ttft_ms"]
    assert high["first_decode_itl_ms"] > low["first_decode_itl_ms"]
    assert low["effective_tpot_ms"] < options["tpot_sla_ms"] < high["effective_tpot_ms"]
    assert low["sla_verdict"] == "PASS"
    assert high["sla_verdict"] == "FAIL"
    assert low["goodput_cluster_tps"] > 0
    assert high["goodput_cluster_tps"] == 0


def test_kv_handoff_transfers_valid_rows_and_reserves_physical_tail_pages():
    case = api.compose_case("deepseek-v3.2", "a5", options={
        "layers": 1, "tp": 1, "kv_cache_dtype": "bf16",
    })
    page_tokens = case.runtime.kv_block_size
    tokens = 6 * page_tokens + 1
    memory = Memory(case)
    plan = compute_pd_handoff_plan(case, case, tokens=tokens, prefill_memory=memory, decode_memory=memory)
    mla, = (transfer for transfer in plan["transfers"] if transfer.component == "mla_kv")
    assert mla.destination_token_span == (0, tokens)
    assert mla.transport_bytes == mla.payload_bytes == tokens * 1152
    allocation, = memory.cache_allocation(tokens)["components"]
    assert allocation["valid"]["mla_kv"]["total"] == mla.payload_bytes
    assert allocation["allocated"]["mla_kv"]["total"] == 7 * page_tokens * 1152
