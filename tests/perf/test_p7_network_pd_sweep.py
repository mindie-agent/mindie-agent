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
from mindie_agent.sim import api
from mindie_agent.sim.prediction.disaggregated.handoff import _pad_mooncake_pull_transfer
from mindie_agent.sim.prediction.pd_connector.handoff import PDHandoff, PDTransfer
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
                      max_num_batched_tokens=32, max_num_input_tokens=8)
    assert _prefill_workspace_tokens(replace(prefill, runtime=runtime), 24) == 8


def test_pd_sweep_finite_arrivals_raise_latency_and_reject_saturation(pd_cases):
    options = dict(total_dies=4, prompt_tokens=32, output_tokens=2, max_sequences_per_dp=1,
                   ttft_sla_ms=100, tpot_sla_ms=100, kv_transfer_bw_gbps=25)
    idle = sweep_pd_disaggregation_ratios(*pd_cases, **options)["ratios"][0]
    capacity = idle["sustainable_rps"]
    assert capacity > 0
    low = sweep_pd_disaggregation_ratios(*pd_cases, **options, arrival_rps=0.05 * capacity)["ratios"][0]
    high = sweep_pd_disaggregation_ratios(*pd_cases, **options, arrival_rps=0.15 * capacity)["ratios"][0]
    assert high["effective_ttft_ms"] > low["effective_ttft_ms"]
    assert high["first_decode_itl_ms"] > idle["first_decode_itl_ms"]
    unstable = sweep_pd_disaggregation_ratios(*pd_cases, **options, arrival_rps=capacity)["ratios"][0]
    assert unstable["reason"] == f"queue_unstable_{idle['bottleneck_stage']}"
    assert unstable["sustainable_rps"] == 0


def test_pull_transport_charges_physical_tail_pages():
    transfer = PDTransfer(0, 1, 769 * 1152, component="mla_kv", destination_token_span=(0, 769))
    padded = _pad_mooncake_pull_transfer(transfer, 769, 768)
    handoff = PDHandoff.build("request", (padded,))
    assert padded.payload_bytes == 769 * 1152
    assert padded.destination_token_span == (0, 769)
    assert handoff.flows()[0].payload_bytes == 1536 * 1152
    assert handoff.capacity_for(1) == 1536 * 1152
